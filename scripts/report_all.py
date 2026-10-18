#!/usr/bin/env python3
"""Read-only reproducible report for 4 MNIST failure and 4 EMNIST transfer runs."""
from __future__ import annotations
import argparse, csv, hashlib, json, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METHODS=('no_remap','spread_stress')
MODES=('lrs','hrs')
CYCLES=(0,10,20,30,40,50,60)
COLORS={('lrs','no_remap'):'#cc6677',('lrs','spread_stress'):'#aa4499',
        ('hrs','no_remap'):'#4477aa',('hrs','spread_stress'):'#228833'}

def accuracy(data,path):
    nested=data.get('soft_2gram') or {}
    val=nested.get('accuracy',data.get('accuracy'))
    if val is None: raise ValueError(f'No accuracy: {path}')
    val=float(val)
    if not 0<=val<=100: raise ValueError(f'Invalid accuracy {val}: {path}')
    return val*100 if val<=1 else val

def filehash(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load_run(root,kind,mode,method,manifest,require_full=True):
    cfgpath=root/('config.json' if kind=='mnist' else 'experiment_config.json')
    if not root.is_dir(): raise FileNotFoundError(root)
    if not cfgpath.is_file(): raise FileNotFoundError(cfgpath)
    config=json.loads(cfgpath.read_text())
    c=config if kind=='mnist' else config.get('source_config',{})
    for k,expected in [('failure_mode',mode),('remap_method',method)]:
        if c.get(k)!=expected: raise ValueError(f'{root}: expected {k}={expected}; got {c.get(k)}')
    manifest[str(cfgpath)]=filehash(cfgpath)
    out={}
    folder_pat=r'(\d+)_mnist' if kind=='mnist' else r'cycle_(\d+)'
    for folder in sorted(root.iterdir()):
        m=re.fullmatch(folder_pat,folder.name) if folder.is_dir() else None
        if not m: continue
        cycle=int(m.group(1)); p=folder/'metrics.json'
        if not p.exists(): continue
        row=json.loads(p.read_text()); manifest[str(p)]=filehash(p)
        result={'accuracy':accuracy(row,p)}
        if kind=='mnist':
            fp=folder/'failed_synapses.npy'; cp=folder/'cumulative_significant_updates.npy'; mp=folder/'connection_mask.npy'
            for x in (fp,cp,mp):
                if not x.exists(): raise FileNotFoundError(x)
            failed=np.load(fp,mmap_mode='r'); counts=np.load(cp,mmap_mode='r'); mask=np.load(mp,mmap_mode='r')
            if failed.shape!=mask.shape or counts.shape!=mask.shape: raise ValueError(f'Mask mismatch: {folder}')
            active=int(np.count_nonzero(mask))
            result.update(failure_pct=100*int(np.count_nonzero(failed & mask))/active,
                          failures=int(np.count_nonzero(failed & mask)),active=active,
                          stress=int(np.asarray(counts,dtype=np.int64).sum()))
            # Only metadata/metrics hashes, not big array hashes; arrays are read-only.
        else:
            for k in ('initial_failure_fraction','final_failure_fraction','letters_significant_updates',
                      'initial_failed_synapses','final_failed_synapses','new_failed_synapses'):
                if row.get(k) is not None: result[k]=float(row[k])
            if 'initial_failure_fraction' in row: result['failure_pct']=100*float(row['initial_failure_fraction'])
        if cycle in out: raise ValueError(f'Duplicate cycle {cycle}: {root}')
        out[cycle]=result
    expected=set(range(1,61)) if kind=='mnist' else set(CYCLES)
    if require_full and expected-set(out): raise ValueError(f'{root}: missing completed cycles {sorted(expected-set(out))}')
    if not out: raise ValueError(f'{root}: no completed records')
    return out

def curveplot(series,output,title,field='accuracy',yaxis='Soft 2-gram accuracy (%)',ylim=None,byfailure=False):
    fig,ax=plt.subplots(figsize=(10,5.6),layout='constrained'); shown=0
    for label,rows,style in series:
        pts=[]
        for cyc,row in sorted(rows.items()):
            x=row.get('failure_pct') if byfailure else cyc
            if field in row and x is not None: pts.append((x,row[field]))
        if not pts: continue
        xx,yy=zip(*pts)
        ax.plot(xx,yy,label=label,lw=1.9,**style); shown+=1
    if not shown: plt.close(fig);return
    ax.set(title=title,xlabel=('Failed functional synapses (%) (inherited for EMNIST)' if byfailure else 'MNIST hardware-aging cycle'),ylabel=yaxis)
    if ylim: ax.set_ylim(*ylim)
    if not byfailure: ax.set_xlim(0,60);ax.set_xticks(range(0,61,10))
    ax.grid(alpha=.25);ax.legend(fontsize=8,ncol=2)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=200);plt.close(fig);print('Saved',output)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=Path('results'))
    p.add_argument('--output-dir',type=Path,default=Path('reports/failure_60_cycles'))
    p.add_argument('--allow-incomplete',action='store_true',help='Generate partial plots when some cycles or transfer runs are absent')
    p.add_argument('--heatmaps',action='store_true',help='Also render EMNIST physical weight maps for both polarities')
    p.add_argument('--location',type=int,default=4)
    args=p.parse_args(argv)
    r=args.results.resolve();out=args.output_dir.resolve()
    if out==r or r in out.parents: raise ValueError('Report output must be outside results/ to ensure raw-data separation')
    out.mkdir(parents=True,exist_ok=True)
    manifest={};data={}
    for mode in MODES:
        for method in METHODS:
            root=r/'hw_failure'/mode/(f'{method}_15cycles_10k_100filters_stress0005' if mode=='lrs' else f'{method}_60cycles_10k_100filters_stress0005')
            # Support both historical naming conventions without guessing unrelated experiments.
            if not root.is_dir():
                matches=list((r/'hw_failure'/mode).glob(f'{method}_*10k_100filters_stress0005')) if (r/'hw_failure'/mode).exists() else []
                if len(matches)!=1: raise ValueError(f'Expected one {mode}/{method} run, got {matches}')
                root=matches[0]
            data[(mode,method,'mnist')]=load_run(root,'mnist',mode,method,manifest,not args.allow_incomplete)
            emroot=r/'emnist_letters_transfer'/(f'eval_{method}' if mode=='lrs' else f'eval_hrs_{method}')
            if emroot.is_dir():
                data[(mode,method,'emnist')]=load_run(emroot,'emnist',mode,method,manifest,not args.allow_incomplete)
            elif not args.allow_incomplete: raise FileNotFoundError(emroot)
    def group(kind,mode=None,method=None):
        ret=[]
        for (m,mm,ds),v in data.items():
            if ds!=kind or (mode and m!=mode) or (method and mm!=method):continue
            ret.append((f'{m.upper()} · {mm.replace("_"," ")}',v,
                        {'color':COLORS[(m,mm)],'linestyle':'--' if m=='lrs' else '-',
                         'marker':'o' if kind=='emnist' else None,'markersize':4}))
        return ret
    for ds in ('mnist','emnist'):
        series=group(ds)
        curveplot(series,out/f'{ds}_four_methods_accuracy.png',f'{ds.upper()} · four fault/remapping strategies',ylim=(0,100))
        curveplot(series,out/f'{ds}_accuracy_vs_failures.png',f'{ds.upper()} accuracy versus physical failures',ylim=(0,100),byfailure=True)
        for mode in MODES:
            curveplot(group(ds,mode=mode),out/f'{ds}_{mode}_two_methods.png',f'{ds.upper()} · {mode.upper()} no-remap vs spread-stress',ylim=(0,100))
        for method in METHODS:
            curveplot(group(ds,method=method),out/f'{ds}_{method}_lrs_vs_hrs.png',f'{ds.upper()} · {method} LRS vs HRS',ylim=(0,100))
    for mode in MODES:
        for method in METHODS:
            combined=group('mnist',mode,method)+group('emnist',mode,method)
            curveplot(combined,out/f'{mode}_{method}_mnist_vs_emnist.png',f'{mode.upper()} · {method}: MNIST vs EMNIST',ylim=(0,100))
    curveplot(group('mnist'),out/'mnist_failure_percent.png','Permanent failures across life cycles',field='failure_pct',yaxis='Failed functional synapses (%)',ylim=(0,100))
    curveplot(group('mnist'),out/'mnist_cumulative_stress.png','Cumulative significant STDP updates',field='stress',yaxis='Cumulative significant updates')
    curveplot(group('emnist'),out/'emnist_new_failures.png','Additional faults during EMNIST training',field='new_failed_synapses',yaxis='Additional failed synapses')
    curveplot(group('emnist'),out/'emnist_stdp_updates.png','Additional significant updates during EMNIST training',field='letters_significant_updates',yaxis='Significant updates during EMNIST training')
    fields=['failure_mode','remap_method','dataset','cycle','accuracy_percent','failure_percent',
            'cumulative_stress','failed_synapses','functional_synapses','initial_failed_synapses',
            'final_failed_synapses','new_failed_synapses','letters_significant_updates']
    with (out/'combined_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for (mode,method,ds),rows in sorted(data.items()):
            for c,v in sorted(rows.items()):
                w.writerow(dict(failure_mode=mode,remap_method=method,dataset=ds,cycle=c,
                    accuracy_percent=v['accuracy'],failure_percent=v.get('failure_pct',''),
                    cumulative_stress=v.get('stress',''),failed_synapses=v.get('failures',''),
                    functional_synapses=v.get('active',''),initial_failed_synapses=v.get('initial_failed_synapses',''),
                    final_failed_synapses=v.get('final_failed_synapses',''),
                    new_failed_synapses=v.get('new_failed_synapses',''),
                    letters_significant_updates=v.get('letters_significant_updates','')))
    if args.heatmaps:
        from scripts import plot_emnist_lrs_weight_heatmaps as lrs_maps
        from scripts import plot_emnist_hrs_weight_heatmaps as hrs_maps
        for mode,module in [('lrs',lrs_maps),('hrs',hrs_maps)]:
            a=r/'emnist_letters_transfer'/('eval_no_remap' if mode=='lrs' else 'eval_hrs_no_remap')
            b=r/'emnist_letters_transfer'/('eval_spread_stress' if mode=='lrs' else 'eval_hrs_spread_stress')
            for cycle in CYCLES:
                if not (a/f'cycle_{cycle:03d}/weights.npy').exists() or not (b/f'cycle_{cycle:03d}/weights.npy').exists():
                    if args.allow_incomplete:continue
                    raise FileNotFoundError(f'Missing heatmap arrays at {mode} cycle {cycle}')
                dest=out/'heatmaps'/mode/f'weights_cycle_{cycle:03d}_loc_{args.location}.png'
                module.plot_comparison(a,b,cycle,args.location,dest,100,12,'physical',True,170)
                print('Saved',dest)
    (out/'input_manifest.json').write_text(json.dumps({'source_hashes_sha256':manifest,'source_results':str(r),
       'generated_with':'python -m scripts.report_all','note':'SHA256 includes configs and metrics JSON; NumPy arrays are read but not hashed.'},indent=2))
    print('Report complete:',out)

if __name__=='__main__':main()
