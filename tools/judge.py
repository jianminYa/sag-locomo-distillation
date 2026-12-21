import os,sys,json,random,math,re,time,hashlib,statistics
from pathlib import Path
from collections import Counter
SEED=42
def pairs(qs):
    train=[q for q in qs if q['split']=='dev']
    test=[q for q in qs if q['split']=='test']
    assert len(train)==68 and len(test)==533 and len(set(q['qid'] for q in qs))==601
    for key in [lambda q:q['conv'],lambda q:re.sub(r'\W+','',q['question'].casefold())]:
        assert not set(map(key,train))&set(map(key,test))
    rows=[]
    for q in train:
        first,second=q['jev']
        teacher={**first,**second}
        for d in q['pool']['rrf100']:
            if str(d) in teacher:
                rows.append((q['qid'],d,float(teacher[str(d)]),int(d in q['gold'])))
    assert len(rows)==5184 and sum(t[3] for t in rows)==100 and all(0<=t[2]<=1 for t in rows)
    return rows,test
def write(f,x):print(json.dumps(x,ensure_ascii=False),file=f,flush=True)
def run(data,device):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer,AutoModelForCausalLM,set_seed
    from peft import get_peft_model,LoraConfig
    tag=['jev','gold'][device]
    set_seed(SEED)
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    modelid='Qwen/Qwen3-1.7B'
    qs=list(map(json.loads,open(data/'questions.jsonl')))
    train,test=pairs(qs)
    docs={(d['conv'],d['id']):d['text'] for d in map(json.loads,open(data/'chunks.jsonl'))}
    lookup={q['qid']:q for q in qs}
    tok=AutoTokenizer.from_pretrained(modelid)
    base=AutoModelForCausalLM.from_pretrained(modelid,dtype=torch.float16,attn_implementation='sdpa')
    base.config.use_cache=False
    base.to('cuda')
    labels=[tok.encode(w,add_special_tokens=False) for w in ['no','yes']]
    assert all(len(l)==1 for l in labels)
    indices=torch.tensor([l[0] for l in labels],device='cuda')
    instruction='Does the memory provide evidence for answering the question, even if only a partial answer or an indirect link? Answer only yes or no.'
    template=tok.apply_chat_template([{'role':'user','content':instruction+'\nQuestion: QUESTION_SLOT\nMemory: MEMORY_SLOT'}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    head,tail=template.split('MEMORY_SLOT')
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    prefixes={k:enc(head.replace('QUESTION_SLOT',q['question'])) for k,q in lookup.items()}
    suffix=enc(tail)
    cache={};truncated=Counter()
    def encode(uid,d):
        key=(lookup[uid]['conv'],d)
        if key not in cache:cache[key]=enc(docs[key])
        passage=cache[key];p=prefixes[uid];room=512-len(p)-len(suffix)
        assert room>32
        if len(passage)>room:truncated[lookup[uid]['split']]+=1
        return p+passage[:room]+suffix
    def logits(net,xs):
        width=((max(map(len,xs))+7)//8)*8
        lengths=torch.tensor([len(x) for x in xs],device='cuda')
        ids=torch.tensor([[tok.pad_token_id]*(width-len(x))+x for x in xs],device='cuda')
        mask=(torch.arange(width,device='cuda')[None,:]>=width-lengths[:,None]).long()
        pos=(mask.cumsum(1)-1).clamp_min(0)
        z=net(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,logits_to_keep=1).logits[:,0].index_select(1,indices).float()
        return z[:,1]-z[:,0]
    def batches(seq,n):
        for i in range(0,len(seq),n):yield seq[i:i+n]
    @torch.inference_mode()
    def evaluate(net,group,subset):
        net.eval()
        hits=0;rec=0;start=time.time()
        with open(group+'.jsonl','x') as f:
            for j,q in enumerate(subset,1):
                uid=q['qid'];pool=q['pool']['rrf100']
                assert pool==q['rank']['rrf'][:100] and len(set(pool))==100
                xs=[encode(uid,d) for d in pool]
                scores=[None]*100
                for ii in batches(sorted(range(100),key=lambda i:len(xs[i])),20):
                    vals=logits(net,[xs[i] for i in ii]).tolist()
                    assert all(map(math.isfinite,vals))
                    for i,v in zip(ii,vals):scores[i]=v
                ranked=[pool[i] for i in sorted(range(100),key=lambda i:-scores[i])[:20]]
                g=set(q['gold']);hits+=int(g<=set(ranked));rec+=len(g&set(ranked))/len(g)
                write(f,dict(qid=uid,ranked=ranked,pool=pool,yes_minus_no=scores))
                if j==1 or j%20==0 or j==len(subset):
                    print(group,j,'/',len(subset),'AE hits',hits,'Recall',round(rec/j,4),'sec',round(time.time()-start),flush=True)
    print(tag,'READY',torch.cuda.get_device_name(),len(train),labels,flush=True)
    base.eval()
    # Verify the frozen backbone before/after tuning using training examples only.
    probe=[encode(t[0],t[1]) for t in train[:4]]
    with torch.no_grad(): raw=logits(base,probe).detach().clone()
    set_seed(SEED)
    net=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=8,lora_alpha=16,lora_dropout=0.,target_modules=['q_proj','v_proj'],bias='none'))
    net.train()
    params=[p for p in net.parameters() if p.requires_grad]
    assert params and all(p.dtype==torch.float32 for p in params)
    opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',init_scale=128)
    rng=random.Random(42);rng.shuffle(train)
    steps=len(train)//32
    assert steps*32==len(train)
    with open(tag+'-train.jsonl','x') as log:
        for step,batch in enumerate(batches(train,32),1):
            lr=5e-5*min(step/10,1)*(.1+.9*min(1,(steps-step+1)/(steps-10)))
            for pg in opt.param_groups:pg['lr']=lr
            xs=[encode(t[0],t[1]) for t in batch]
            y=torch.tensor([float(t[2+device]) for t in batch],device='cuda')
            for attempt in range(12):
                opt.zero_grad(set_to_none=True);total=0.
                for ii in batches(sorted(range(32),key=lambda i:len(xs[i])),4):
                    with torch.autocast('cuda',dtype=torch.float16):
                        z=logits(net,[xs[i] for i in ii])
                        loss=F.binary_cross_entropy_with_logits(z,y[ii],reduction='sum')/32
                    scaler.scale(loss).backward();total+=loss.detach().item()
                scaler.unscale_(opt)
                norm=torch.nn.utils.clip_grad_norm_(params,1.)
                old=scaler.get_scale();scaler.step(opt);scaler.update()
                if scaler.get_scale()>=old:break
            else:raise RuntimeError('unstable gradient')
            assert math.isfinite(total) and math.isfinite(float(norm))
            write(log,dict(step=step,loss=total,lr=lr,norm=float(norm),attempt=attempt,examples=batch))
            if step==1 or step%10==0 or step==steps:print(tag,'TRAIN',step,steps,round(total,5),flush=True)
    opt.zero_grad(set_to_none=True)
    net.save_pretrained(tag+'-adapter',save_embedding_layers=False)
    torch.cuda.empty_cache()
    net.eval()
    with net.disable_adapter(),torch.no_grad():
        torch.testing.assert_close(logits(net,probe),raw,rtol=.001,atol=.01)
        evaluate(net,'base'+str(device),test[device::2])
    evaluate(net,tag,test)
    print(tag,'DONE truncated',dict(truncated),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
