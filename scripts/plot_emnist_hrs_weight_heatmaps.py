#!/usr/bin/env python3
"""Compare trained EMNIST A-J weights for no-remap and spread-stress HRS runs.

The source arrays are the *saved physical weights* with shape [900,400].
For each local receptive-field location, 100 filters each have 144 connected
physical synapses, displayed in original 12x12 physical-slot order.

Example:
 python3 plot_emnist_hrs_weight_heatmaps.py \
   --no-remap results/emnist_letters_transfer/eval_no_remap_hrs \
   --spread-stress results/emnist_letters_transfer/eval_spread_stress_hrs \
   --output-dir results/emnist_letters_transfer/weight_comparison
"""
import argparse
from pathlib import Path
import re
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def stage(root, cycle):
    p = root / f'cycle_{cycle:03d}'
    if not p.is_dir():
        # Support nonstandard zero padding, without silently mixing cycles.
        matches = [q for q in root.iterdir() if q.is_dir() and re.fullmatch(r'cycle_0*'+str(cycle), q.name)]
        if len(matches) != 1:
            raise FileNotFoundError(f'Could not uniquely find cycle {cycle} under {root}')
        p = matches[0]
    return p


def available_cycles(root):
    return {int(p.name.split('_')[1]) for p in root.glob('cycle_*')
            if p.is_dir() and p.name.split('_')[1].isdigit() and (p/'weights.npy').is_file()}


def load_maps(root, cycle, location, n_filters, kernel):
    d = stage(root, cycle)
    w = np.load(d/'weights.npy', allow_pickle=False)
    if w.ndim != 2 or w.shape[0] % n_filters or w.shape[1] != 400:
        raise ValueError(f'Unexpected weight shape {w.shape} in {d}. Expected [locations*{n_filters}, 400].')
    nloc = w.shape[0] // n_filters
    if location >= nloc:
        raise ValueError(f'Location {location} unavailable: valid range 0..{nloc-1}')
    # 20x20 crop, 12x12 kernel, stride 4 => 3x3 local positions.
    cols = (20-kernel)//4+1
    y0, x0 = divmod(location, cols)
    y0 *= 4
    x0 *= 4
    indices = np.array([(y0+dy)*20+x0+dx for dy in range(kernel) for dx in range(kernel)])
    rows = slice(location*n_filters, (location+1)*n_filters)
    patches = w[rows][:, indices].reshape(n_filters, kernel, kernel)
    failed_path = d/'final_failed_synapses.npy'
    if not failed_path.is_file():
        raise FileNotFoundError(f'{failed_path} missing: needed to mark permanent HRS failures')
    faults = np.load(failed_path, allow_pickle=False).astype(bool)
    if faults.shape != w.shape:
        raise ValueError(f'Fault mask shape {faults.shape} != weight shape {w.shape} in {d}')
    failed_patches = faults[rows][:, indices].reshape(n_filters, kernel, kernel)
    return patches, failed_patches


def draw_sheet(ax, patches, failures, filter_ids, vmin, vmax, mark_failed=False):
    k = patches.shape[-1]
    grid_cols = 10
    grid_rows = (len(filter_ids)+grid_cols-1)//grid_cols
    # A narrow gray separator makes each filter legible while preserving values.
    pad = 1
    sheet = np.full((grid_rows*(k+pad)-pad, grid_cols*(k+pad)-pad), np.nan)
    mask_sheet = np.zeros_like(sheet, dtype=bool)
    for pos, filt in enumerate(filter_ids):
        r,c = divmod(pos,grid_cols)
        yy,xx=r*(k+pad),c*(k+pad)
        sheet[yy:yy+k, xx:xx+k] = patches[filt]
        mask_sheet[yy:yy+k,xx:xx+k] = failures[filt]
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#e3e5e9')
    im = ax.imshow(sheet, cmap=cmap, interpolation='nearest', vmin=vmin, vmax=vmax)
    ax.set_xticks([c*(k+pad)+(k-1)/2 for c in range(grid_cols)])
    ax.set_xticklabels([str(i+1) for i in range(10)], fontsize=7)
    ax.set_yticks([r*(k+pad)+(k-1)/2 for r in range(grid_rows)])
    ax.set_yticklabels([str(r*10+1) for r in range(grid_rows)], fontsize=7)
    ax.tick_params(length=0)
    ax.set_xlabel('Filter columns (10 filters per row)', fontsize=9)
    if mark_failed:
        ys,xs=np.nonzero(mask_sheet)
        # Tiny black dots denote physically failed synapses, without altering colors.
        ax.scatter(xs,ys,s=0.35,c='black',alpha=.65,marker='.',linewidths=0,rasterized=True)
    return im


def plot_comparison(no_root, spread_root, cycle, location, output, n_filters, kernel,
                    scale, mark_failed, dpi):
    a,fa=load_maps(no_root,cycle,location,n_filters,kernel)
    b,fb=load_maps(spread_root,cycle,location,n_filters,kernel)
    if scale=='physical':
        lo,hi=.01,1.
    elif scale=='shared':
        lo,hi=float(min(a.min(),b.min())),float(max(a.max(),b.max()))
        if lo==hi: hi=lo+1e-7
    else:
        raise ValueError(scale)
    filter_ids=list(range(n_filters))
    fig,axes=plt.subplots(1,2,figsize=(20,10.3),layout='constrained')
    im=draw_sheet(axes[0],a,fa,filter_ids,lo,hi,mark_failed)
    draw_sheet(axes[1],b,fb,filter_ids,lo,hi,mark_failed)
    for ax,label,m in [(axes[0],'No remap',fa),(axes[1],'Spread stress',fb)]:
        ax.set_title(f'{label} | final HRS faults: {m.sum():,}/{m.size:,} ({m.mean():.1%})',fontsize=13,pad=12)
    fig.suptitle(f'EMNIST Letters A–J — physical synaptic weights | MNIST aging cycle {cycle} | RF location {location}',fontsize=16)
    cb=fig.colorbar(im,ax=axes.tolist(),fraction=.018,pad=.01,shrink=.85)
    cb.set_label('Conductance weight G/G_high (no normalization)',fontsize=11)
    if mark_failed:
        fig.text(.5,.006,'Black microdots indicate permanent HRS-failed synapses; colors represent actual saved weights.',ha='center',fontsize=9)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=dpi,bbox_inches='tight')
    plt.close(fig)
    return {'cycle':cycle,'location':location,'no_remap_failed':int(fa.sum()),'spread_stress_failed':int(fb.sum()),'no_remap_mean':float(a.mean()),'spread_stress_mean':float(b.mean()),'vmin':lo,'vmax':hi}


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--no-remap',type=Path,default=Path('results/emnist_letters_transfer/eval_no_remap_hrs'))
    p.add_argument('--spread-stress',type=Path,default=Path('results/emnist_letters_transfer/eval_spread_stress_hrs'))
    p.add_argument('--output-dir',type=Path,default=Path('results/emnist_letters_transfer/weight_comparison'))
    p.add_argument('--cycles',nargs='+',type=int,default=None,help='Default: all cycles available in BOTH folders')
    p.add_argument('--location',type=int,default=4,help='RF location from 0..8 (default 4 = center)')
    p.add_argument('--scale',choices=['physical','shared'],default='physical',help='physical: fixed 0.01..1; shared: both methods use same true observed min..max per cycle')
    p.add_argument('--mark-failed',action='store_true',help='Overlay subtle dots for permanent HRS faults')
    p.add_argument('--dpi',type=int,default=170)
    a=p.parse_args()
    if not a.no_remap.is_dir() or not a.spread_stress.is_dir():
        p.error('Both EMNIST result folders must exist. Supply --no-remap and --spread-stress paths.')
    cycles=a.cycles if a.cycles is not None else sorted(available_cycles(a.no_remap) & available_cycles(a.spread_stress))
    if not cycles:
        p.error('No common cycles found with saved weights.npy')
    reports=[]
    for cycle in cycles:
        path=a.output_dir/f'emnist_weights_cycle_{cycle:03d}_location_{a.location}.png'
        stats=plot_comparison(a.no_remap,a.spread_stress,cycle,a.location,path,100,12,a.scale,a.mark_failed,a.dpi)
        reports.append(stats)
        print(f'Cycle {cycle:3d}: {path} | no-remap {stats["no_remap_failed"]} / spread-stress {stats["spread_stress_failed"]} failures in displayed location',flush=True)
    (a.output_dir/'weight_heatmap_summary.json').write_text(json.dumps(reports,indent=2)+'\n')
    print(f'Saved {len(reports)} comparison PNG(s) to {a.output_dir}')

if __name__=='__main__': main()
