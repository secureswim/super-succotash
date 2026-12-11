"""Regenerate the four-page LDLS report from local, completed experiment artifacts."""
from pathlib import Path
import sys, json, csv, hashlib, textwrap, os, tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from evaluation.pass_at_k import evaluate
from training.data import load_groups,read_jsonl,dpo_batches
R=Path("results")
Q=R/"cpu-20261210-evening"
D=R/"heldout-dpo-comparison-20261210"
B=R/"heldout-original-b2-20261210"
P=Path("build/round2-results")
F=Path("build/bf16-supplement")
out=Path("docs/round2-report.pdf")
def read(p):return json.loads(p.read_text(encoding="utf8"))
pilot=read(Path(__file__).resolve().parents[1]/"async_round2/pilot-results.json")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def waves(folder,arm):return [folder/f"{arm}-wave{i}.jsonl" for i in (1,2)]
ref=list(map(load_groups,waves(D,'original-dpo')))
ids=[r['task_id'] for r in ref[0]]
assert len(set(ids))==40
models=[(D,'base','Base'),(D,'original-dpo','DPO R1'),(B,'corrected-b2-r1','Corrected B2 R1'),(B,'naive-b2-r1','Naive B2 R1')]
models+=[(Q,a+'-r2',b+' R2') for a,b in zip(['dpo','corrected','fresh','cap1'],['DPO','Mixed B2','Fresh B2','Cap 1 B2'])]
models += [(R/'heldout-kto-820482-pcores', 'kto', 'KTO R1'),
           (Q, 'r1-f16', 'DPO R1 / F16'), (Q, 'r2-f16', 'DPO R2 / F16')]
expected_f16 = '184ebdf9e9c03213b5293971cee9de34bcd4ee0356517f59baf13524dcc36462'
scores={}
diagnosis=read(Path("docs/evidence/dpo-r2/summary.json"))
for folder,arm,label in models:
    paths=waves(folder,arm)
    if not all(p.exists() for p in paths):
        raise FileNotFoundError(f'Missing waves for {label}: {paths}')
    w=list(map(load_groups,paths))
    for x,y in zip(w,ref):
        for row,base in zip(x,y,strict=True):
            assert all(row[k]==base[k] for k in ('prompt_ids','task_id','max_tokens'))
            settings = row['sampler']
            assert all(settings.get(k) == base['sampler'].get(k) for k in (
                'seed','threads','mode','count','temperature','context','top_k','top_p',
                'min_p','repeat_penalty','pruning','prompt_source','date_string',
                'few_shot_sha256'))
            is_f16 = arm.endswith('-f16')
            assert settings['quantization'] == ('F16' if is_f16 else 'Q4_K_M')
            assert settings['sha256'] == (expected_f16 if is_f16 else base['sampler']['sha256'])
    if folder == Q:
        adapter = {'r1-f16':'dpo-r1.gguf', 'r2-f16':'dpo-r2-f32.gguf'}.get(arm, arm+'-f32.gguf')
        assert w[0][0]['sampler']['adapter_sha256'] == sha(Path('models')/adapter)
    scores[label]=evaluate(w,ids)
print(scores,flush=True)
bench=read(Q/'benchmark.json')
groups=[load_groups(R/f'round{i}.jsonl') for i in (0,1)]
mix=[sum(len(set(r['rewards']))>1 for r in g) for g in groups]
assert mix==[86,87]
reward=[np.mean([r['rewards'] for r in g]) for g in groups]
pairs=[list(dpo_batches(g,R/f'pairs{i}.jsonl')) for i,g in enumerate(groups)]
unique=[len({(r['task_id'],tuple(t)) for r in batch for t in r['token_ids']}) for batch in pairs]
logs={}
for folder,jobs in [(P,[538,539,553,554]),(F,[625,626,627,628])]:
    for j in jobs:
        rows=[json.loads(l) for l in (folder/f'slurm-820{j}.out').read_text().splitlines() if l.startswith('{"epoch"')]
        assert len(rows)==(212 if j in (538,625) else 346)
        logs[j]=rows
cache=read(F/'groups.json')['batches']
def ess(g):
    seq=[]
    for r in g:
        key=hashlib.sha256(json.dumps([r['prompt_ids'],r['token_ids']],separators=(',',':')).encode()).hexdigest()
        for (old,_),mu in zip(cache[key],r['behavior_logprobs'],strict=True):
            seq.append(np.sum(np.subtract(old,mu)))
    weights=np.exp(seq-np.max(seq))
    return weights.sum()**2/(weights@weights)
eff=list(map(ess,groups))
gap=np.loadtxt(R/'round0-gap.csv',skiprows=1)
with (Path(__file__).resolve().parents[1] / 'gpu_budget.csv').open(newline='', encoding='utf-8') as ledger:
    minutes=sum(float(r['minutes']) for r in csv.DictReader(ledger) if r['minutes'].strip())
print('ESS',eff,'reward',reward,'unique',unique,'budget',minutes,flush=True)
ink='#142e46'; teal='#087e79'; orange='#bd5127'; grey='#546879'
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#aab8c1','text.color':ink,'axes.labelcolor':ink,'xtick.color':grey,'ytick.color':grey,'pdf.fonttype':42})
fd,tmp=tempfile.mkstemp(suffix='.pdf',dir=out.parent)
os.close(fd)
pdf=PdfPages(tmp)
def page(n,title,deck):
    global fig
    fig=plt.figure(figsize=(8.27,11.69))
    fig.text(.075,.953,'LDLS    /    CAMPUS TEXT-TO-SQL                                     CPU SAMPLING    +    GPU TRAINING',color=teal,weight='bold',fontsize=9)
    fig.text(.075,.895,title,weight='bold',fontsize=21)
    fig.text(.075,.86,deck,fontsize=10,color=grey)
    fig.text(.075,.034,'LDLS   /   two rounds'+f'                                             {n}   /   4',color=grey)
def finish():
    pdf.savefig(fig);plt.close(fig)
def block(y,h,t):
    fig.text(.075,y,h,fontsize=12,weight='bold',color=teal)
    fig.text(.075,y-.016,textwrap.fill(t,100),va='top',fontsize=9.2,linespacing=1.37)
def ax(x,y,w,h,title):
    a=fig.add_axes([x,y,w,h]);a.set_title(title,loc='left',weight='bold',fontsize=10,pad=9)
    a.grid(axis='y',alpha=.15);a.set_axisbelow(True);return a
def table(box,headers,rows,widths):
    a=fig.add_axes(box);a.axis('off')
    t=a.table(cellText=rows,colLabels=headers,cellLoc='left',colLoc='left',colWidths=widths,bbox=[0,0,1,1])
    t.auto_set_font_size(False);t.set_fontsize(8.5)
    for (i,j),c in t.get_celld().items():
        c.set_edgecolor('white');c.set_facecolor(ink if not i else ('#e7f3f1' if i%2 else '#f3f6f8'))
        if not i:c.set_text_props(color='white',weight='bold')
def bars(a,labels,vals,fmt):
    b=a.bar(labels,vals,color=[grey,teal,orange][:len(vals)],width=.55)
    a.set_ylim(0,max(vals)*1.26);a.bar_label(b,labels=[format(v,fmt) for v in vals],padding=3)
page(1,'Batched sampling raised throughput 2.65×','Llama 3.2 1B Instruct   /   Q4_K_M   /   3 CPU threads   /   4,096-token context')
block(.805,'Measurement design','We sampled eight SQL completions per task on T01-01, T06-01, T13-01 and T20-05 with seed 42 and a 384-token limit. A1 shares prompt state and batches active sequences. A2 removes schema context using anchors. The laptop used AC power and performance cores. This small sweep measures throughput. Reward estimates use just 32 completions per mode.')
modes=['Naive','A1','A1 + A2'];m=[bench[k] for k in ['naive','shared','pruned']]
bars(ax(.105,.495,.35,.16,'Rollouts per hour'),modes,[v['rollouts_per_hour'] for v in m],',.0f')
bars(ax(.59,.495,.33,.16,'Mean prefill tokens'),modes,[v['mean_prefill_tokens'] for v in m],',.0f')
table([.075,.326,.85,.115],['Mode','Decode tok/s','Reward','Peak RSS (GB)','Prompt KV (MB)'],[[label,f"{v['decode_tokens_per_second']:.2f}",f"{v['mean_reward']:.2%}",f"{v['peak_rss_bytes']/1e9:.3f}",f"{v['mean_serialized_prompt_kv_bytes']/1e6:.2f}"] for label,v in zip(modes,m)],[.16,.21,.16,.22,.25])
block(.283,'Why eight streams do not yield an eightfold gain','Shared decode averaged 3.29 active streams because completions ended at different times. Reusing weights across streams helps memory-bound decode. At 49.71 GB/s STREAM bandwidth, the weights-only ceilings were 61.55 and 202.57 tok/s for naive and shared. Actual decode gained 24%. Avoiding repeated prefill also contributed to the end-to-end gain.')
block(.149,'Schema pruning','A2 reached 3.14× naive throughput and cut serialized prompt state by 54%. Peak RSS fell only slightly because the serialized state measures one prompt and the process also holds weights and runtime buffers. Training on pruned rollouts must condition on the pruned prompt. These reward estimates cover four tasks.')
finish()
page(2,'Learning from off-policy SQL samples','212 training tasks per round   /   8 samples each   /   execution-based binary reward')
bars(ax(.12,.635,.34,.152,'Mean training reward'),['Base','DPO R1'],reward,'.1%')
bars(ax(.59,.635,.33,.152,'Zero-variance groups'),['Round 0','Round 1'],[1-v/212 for v in mix],'.1%')
block(.565,'Which objective uses more data?',f'Round 0 had 126 uniform groups out of 212 (59.4%), just under the calibration guideline. Round 1 had 125. B2 uses all eight samples in mixed groups, giving 688 and 696 sample positions. Length matching kept 94 and 106 DPO pairs, or 188 and 212 positions ({unique[0]} and {unique[1]} distinct task and token sequences). DPO achieved higher R1 pass@1 despite consuming fewer positions.')
block(.428,'Objectives and controls','DPO rewards a larger chosen-versus-rejected log-probability margin relative to the base. We kept the base reference fixed to anchor the preference margin across rounds. Corrected B2 standardizes group rewards, clips the current-to-old ratio at 1 ± 0.2 and caps the old-to-behavior weight at 2. Naive B2 uses behavior in the clipped ratio and drops the separate weight. The KL penalty coefficient is 0.02.')
block(.294,'Training and reproducibility',f'Bhaskera trained rank-16 LoRA with alpha 32 on four attention and three MLP projections per layer. We used NF4 QLoRA and BF16 scoring. Round 1 used 212 training groups. The GPU ledger documents at least {minutes:.2f} of about 300 team minutes. The successful 3B run took 4 minutes 25 seconds in Slurm. Both async durations are lower bounds.')
block(.195,'Llama 3.2 3B bonus on Q4_K_M','Across 40 held-out tasks, base pass@1 / pass@8 was 34.69% / 78.04% (222/640 correct). DPO after 187 pairs scored 22.66% / 28.50% (145/640), down 12.03 and 49.54 percentage points.')
block(.116,'Checks C1 through C4','Replay matched 20 completions with zero maximum log-probability error. The toy policy test recovered the best action. DPO agreed with TRL on eight fixture pairs within 0.0001. The unclipped B2 gradient matched REINFORCE with a group baseline.')
finish()
page(3,'Precision and stale data have distinct effects','Round 2 training   /   original NF4 in blue-green   /   BF16 in orange')
for i,(key,title) in enumerate([('loss','DPO loss'),('margin','DPO margin'),('accuracy','DPO accuracy'),('clip_fraction','B2 clip fraction'),('mean_weight','B2 mean weight'),('kl','B2 sampled KL')]):
    a=ax(.105+.298*(i%3),.68-.204*(i//3),.226,.118,title)
    for j,c in zip(([538,625] if i<3 else [539,626]),[teal,orange]):
        y=np.array([r[key] for r in logs[j]])
        if key=='kl':a.set_yscale('log');a.plot(y,color=c,lw=.75)
        else:a.plot(np.arange(9,len(y)),np.convolve(y,np.ones(10)/10,'valid'),color=c,lw=1)
    a.set_xlabel('Update index')
fig.text(.075,.411,'Ten-update moving means except sampled KL, shown per update on a log scale.',fontsize=8,color=grey)
block(.382,'BF16 removed the initial mismatch','Initial maximum log-probability gaps fell to zero from 12.57 for DPO and 9.31 for B2. Initial B2 clipping fell from 17.95% to zero. Both DPO runs reached 100% training preference accuracy in epoch two.')
block(.301,'The first stale group still produced an extreme KL','At update 87, the first stale group pushed sampled KL to 202,053 for NF4 and 206,590 for BF16. The BF16 fresh-only maximum over 346 updates was 63.60. The estimator can amplify rare tokens.')
block(.222,'Cap ablation','On Q4, cap 1 gained 0.16 points at pass@1 and 1.96 at pass@8 over cap 2. The cap leaves the KL term uncapped.')
start,end=(pilot['policies'][version] for version in ('0','2'))
block(.153,'Async B2 pilot on four held-out tasks',
      f"Two GPU updates used eight groups. Update 2 used rollouts from policies 0 and 1. Pass@1 went from {start['pass@1']*100:.3f}% to {end['pass@1']*100:.3f}%, and pass@8 from {start['pass@8']*100:.2f}% to {end['pass@8']*100:.2f}% (rounded). Update 2 ESS was 8.99% at lag 1 and 31.68% at lag 0. No CPU shard overlapped a GPU optimizer window.")
finish()
page(4,'Held-out SQL execution and policy drift','40 tasks   /   two independent seed ranges   /   16 samples per task   /   paired prompts')
a=ax(.115,.662,.355,.132,'Round 0 token log(old / behavior)')
a.hist(gap,bins=90,color=teal);a.set_yscale('log');a.axvline(np.log(2),color=orange);a.set_ylabel('Tokens')
bars(ax(.595,.662,.32,.132,'Sequence ESS / 1,696'),['Stale','Fresh'],[v/1696 for v in eff],'.2%')
block(.596,'Weight collapse',f'{np.mean(gap>np.log(2)):.2%} of Round 0 tokens exceeded cap 2. Under DPO R1, stale ESS was {eff[0]:.2f} versus {eff[1]:.2f} fresh. Products over long sequences concentrate weight on a few samples. Capping per token limits individual contributions while introducing bias. Naive R1 clipped 26.66% vs. 25.47% for corrected B2. Mean sampled KL was 2.40 vs. 2.47. Held-out differences were -0.16 and +1.07 points, showing little consistent advantage.')
def row(label):
    return [label]+[f'{scores[label][k]:.2%}' if label in scores else 'Pending' for k in ('pass@1','pass@8')]
for i in range(2):
    table([.075+.438*i,.298,.415,.183],['Policy','Pass@1','Pass@8'],[row(label) for _,_,label in models[6*i:6*i+6]],[.5,.25,.25])
def compare(a,b):
    if a not in scores or b not in scores:return 'pending'
    return ' / '.join(f"{100*(scores[a][k]-scores[b][k]):+.2f}" for k in ['pass@1','pass@8'])+' pp'
fig.text(.075,.275,'Six required policies at left. Controls and bonus at right. Differences use pass@1 / pass@8.',fontsize=8)
fig.text(.075,.252,'Mixed minus fresh: '+compare('Mixed B2 R2','Fresh B2 R2')+'     Cap 1 minus cap 2: '+compare('Cap 1 B2 R2','Mixed B2 R2'),fontsize=8.5)
block(.217,'DPO R2 widened the margin while losing likelihood',
      f"R2 assigned lower probability to {diagnosis['chosen_declined']}/{diagnosis['pairs']} chosen answers "
      f"(median {diagnosis['chosen_median_change_nats']:.1f} nats). Rejected answers fell faster "
      f"(median {diagnosis['rejected_median_change_nats']:.1f}). Held-out accuracy still fell on F16. "
      "One F16 reward differs under local SQLite (CONCAT); we retain the returned score.")
block(.125,'C5 greedy agreement and gold perplexity','Across 20 prompts, original DPO matched HF on 9 with Q4_K_M (gold perplexity 1.7546 vs 1.6739, HF then GGUF). Retuned BF16 DPO matched 0 on Q4 and 19 on F16. The base matched 0 on Q4 (1.5252 vs 1.4945). Only 8 of 20 base splits had HF gaps below 0.5.')
finish()
pdf.close()
os.replace(tmp,out)
