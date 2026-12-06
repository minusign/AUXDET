"""Archive existing AuxDet evidence and render paper tables/figures on CPU.

Never constructs a model, evaluates AP, modifies a source file or loads a
checkpoint. Ambiguous optional sources stay unresolved unless --sources-json
explicitly selects one. Missing evidence is reported, not synthesized.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.analysis_tools.analyze_rahmoe_routing import file_digest, write_json  # noqa: E402
from tools.analysis_tools.analyze_auxdet_domains import new_output  # noqa: E402

MODELS = dict(A='Baseline', B='P2 RAHMoE', C='Quality', D='P2 RAHMoE + Quality')
COLORS = dict(A='#4C566A', B='#4477AA', C='#228833', D='#CC6677')
FOLDERS = ('01_main_results', '02_ablation', '03_moe_analysis', '04_quality_analysis',
           '05_domain_analysis', '06_complexity', '07_detection_cases', '08_architecture',
           'source_data', 'tables', 'figures')
KINDS = {'routing_summary.json': 'routing', 'branch_summary.json': 'branch',
         'quality_summary.json': 'quality', 'domain_summary.json': 'domain',
         'complexity_summary.json': 'complexity', 'summary.json': 'other'}
PERCENT = {'ap50', 'recall', 'precision', 'AP50_unrounded', 'mAP_unrounded',
           'official_recall', 'mean_gate', 'top1_fraction', 'target_mean', 'background_mean'}


def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def rows_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for r in rows for k in r)) or ['status', 'reason']
    with Path(path).open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def safe_value(node):
    """Read resolved config literals without importing/executing config code."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict':
        if node.args or any(k.arg is None for k in node.keywords):
            raise ValueError('nonliteral dict')
        return {k.arg: safe_value(k.value) for k in node.keywords}
    if isinstance(node, (ast.List, ast.Tuple)):
        return [safe_value(x) for x in node.elts]
    if isinstance(node, ast.Dict):
        return {safe_value(k): safe_value(v) for k,v in zip(node.keys,node.values)}
    return ast.literal_eval(node)


def read_config(path):
    result = {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0], ast.Name):
            try:
                result[node.targets[0].id] = safe_value(node.value)
            except (ValueError, TypeError, SyntaxError):
                pass
    return result


def config_identity(cfg):
    # Inherited, unresolved configs cannot establish absence of a module.
    if '_base_' in cfg:
        return None, None
    if cfg.get('load_from') is not None or cfg.get('resume'):
        return None, None
    model = cfg.get('model', {})
    neck, roi = model.get('neck', {}), model.get('roi_head', {})
    if model.get('backbone', {}).get('type') != 'ResNet' or neck.get('type') != 'AuxFPN':
        return None, None
    moe = neck.get('enable_rahmoe', False)
    if moe and neck.get('rahmoe_position') != 'p2_bottleneck':
        return None, None
    if neck.get('heatmap_enabled') or neck.get('heatmap_gate_enabled'):
        return None, None
    router=neck.get('rahmoe_cfg', {})
    conditioning=router.get('metadata_conditioning_type')
    if conditioning is None:
        conditioning='logit_bias' if router.get('metadata_conditioned_router') else 'visual'
    if conditioning != 'visual':
        return None, None
    quality = roi.get('quality_enabled', roi.get('type') == 'QualityAwareStandardRoIHead')
    role = ('D' if moe else 'C') if quality else ('B' if moe else 'A')
    epochs = cfg.get('train_cfg', {}).get('max_epochs')
    return role, epochs


def failure_reason(path, root):
    for parent in [Path(path).parent, *Path(path).parents]:
        if (parent/'FAILED.json').exists():
            return 'FAILED.json in run or ancestor'
        if parent == root:
            break
    return None


def complete_summary(kind, s, path, root):
    reason = failure_reason(path, root)
    if reason:
        return reason
    if s.get('smoke_only') or s.get('completed') is False or 'smoke' in str(path).lower():
        return 'smoke or explicitly incomplete run'
    if not s.get('checkpoint_sha256'):
        return 'checkpoint identity not established'
    images = s.get('image_count', s.get('images', s.get('actual_images', s.get('full_split_images'))))
    gt = s.get('gt_count', s.get('actual_gt', s.get('full_split_normal_gt')))
    if kind != 'complexity' and (images != 2000 or gt != 4884):
        return f'incomplete/unverified validation counts: {images}/{gt}'
    required = {'routing':['routing_ablation.csv','expert_usage.csv','target_background_gates.csv'],
                'branch':['branch_ablation.csv','branch_feature_stats.csv'],
                'quality':['quality_iou_correlation.csv','quality_by_iou.csv'],
                'domain':['overall_metrics.csv'], 'complexity':['parameter_counts.csv']}
    if any(not (Path(path).parent/name).is_file() for name in required.get(kind, [])):
        return 'required output artifact missing'
    if kind == 'branch' and not s.get('restoration', {}).get('restored'):
        return 'branch parameter restoration not verified'
    return None


class Archive:
    def __init__(self, root, output):
        self.root, self.output = Path(root).resolve(), Path(output)
        self.artifacts, self.inventory, self.issues, self.selection = {}, [], [], {}
        self.figure_index, self.table_index = [], []
        self.overrides = {}
        self.training_shas = {}
        self.checkpoints, self.dataset_sha256 = {}, None

    def resolve(self, path):
        path = Path(path)
        if path.exists():
            return path.resolve()
        parts = path.parts
        if 'paper_experiments' in parts:
            candidate = self.root.joinpath(*parts[parts.index('paper_experiments')+1:])
            if candidate.exists():
                return candidate.resolve()
        if not path.is_absolute() and (self.root/path).exists():
            return (self.root/path).resolve()
        return path

    def use(self, path, checkpoint=None, category=None):
        path = self.resolve(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        key = str(path)
        if key not in self.artifacts:
            sha = file_digest(path)
            record = dict(path=key, sha256=sha, bytes=path.stat().st_size,
                          checkpoint_sha256=checkpoint, category=category)
            # Large caches/checkpoints stay in place; register a fingerprint only.
            if path.suffix in ('.csv','.json','.log','.py') and path.stat().st_size < 20_000_000:
                copy = self.output/'source_data'/f'{sha[:12]}_{path.name}'
                if not copy.exists():
                    shutil.copyfile(path,copy)
                record['archived_copy'] = str(copy.relative_to(self.output))
            self.artifacts[key] = record
        return path

    def csv(self, path, checkpoint=None):
        return rows_csv(self.use(path, checkpoint))

    def json(self, path, checkpoint=None):
        return read_json(self.use(path, checkpoint))

    def choose(self, role, candidates):
        # Repeated numeric equality alone is not enough to establish equivalence.
        candidates = sorted(set(str(Path(x).resolve()) for x in candidates))
        override = self.overrides.get(role)
        if override:
            wanted = str(self.resolve(override))
            if wanted not in candidates:
                self.issues.append(f'{role}: explicit selection is absent or failed validation: {wanted}')
                return None
            chosen = wanted
        elif len(candidates) == 1:
            chosen = candidates[0]
        else:
            self.issues.append(f'{role}: {len(candidates)} eligible sources; '
                               'none selected' + (': '+', '.join(candidates) if candidates else ''))
            self.selection[role] = dict(status='conflict' if candidates else 'missing', candidates=candidates)
            return None
        self.selection[role] = dict(status='selected', path=chosen, candidates=candidates,
                                    rule='explicit override' if override else 'sole eligible source')
        return Path(chosen)

    def table(self, code, title, rows, note=''):
        rows = list(rows)
        if not rows:
            rows = [dict(status='unavailable', reason='No unambiguous verified source; see source manifest')]
        save_csv(self.output/'tables'/f'{code}.csv', rows)
        raw_fields = list(dict.fromkeys(k for row in rows for k in row))
        preferred={
            'T01':['model','epochs','best_epoch','ap50','seed','status'],
            'T02':['model','images','normal_gt','ap50','recall','tp','fp','fn','precision','fppi'],
            'T03':['experiment','mode','AP50_unrounded','official_recall','fusion_on_minus_off_pp','tp','fp','fn'],
            'T04':['experiment','AP50_unrounded','recall','paired_delta_pp','paired_comparison','retained_components'],
            'T05':['model','group','images','normal_gt','ap50','recall'],
            'T06':['model','group','images','normal_gt','ap50','recall'],
            'T07':['model','size_group','normal_gt','ap50','recall','global_matching_recall'],
            'T08':['model','params_m','conv_linear_gmacs','ap50','recall'],
            'T09':['model','module','params_m','conv_linear_gmacs']}
        fields=[k for k in preferred.get(code,raw_fields) if k in raw_fields] or raw_fields
        def display(key,value):
            if key=='model': return MODELS.get(value,str(value))
            v = number(value)
            if v is None:
                return '' if value is None else str(value)
            if key in PERCENT or key.endswith('_ap50') or key.endswith('_recall'):
                return f'{100*v:.{4 if code in ("T03","T04") else 2}f}%'
            if key.endswith('_pp'):
                return f'{v:+.4f} pp'
            if key == 'params_m' or key.endswith('_gmacs'):
                return f'{v:.6f}'
            return str(value)
        lines = ['| '+' | '.join(fields)+' |','| '+' | '.join('---' for _ in fields)+' |']
        lines += ['| '+' | '.join(display(k,r.get(k)).replace('|','\\|').replace('\n',' ') for k in fields)+' |'
                  for r in rows]
        (self.output/'tables'/f'{code}.md').write_text(f'# {title}\n\n{note}\n\n'+'\n'.join(lines)+'\n')
        def tex(s):
            return ''.join({'\\':r'\textbackslash{}','_':r'\_','%':r'\%','&':r'\&',
                            '#':r'\#','$':r'\$','{':r'\{','}':r'\}','~':r'\textasciitilde{}',
                            '^':r'\textasciicircum{}'}.get(c,c) for c in str(s))
        body = ['% Requires \\usepackage{booktabs}; long source paths may require resizing.',
                '\\begin{tabular}{'+'l'*len(fields)+'}', '\\toprule',
                ' & '.join(map(tex,fields))+r' \\', '\\midrule']
        body += [' & '.join(tex(display(k,r.get(k))) for k in fields)+r' \\' for r in rows]
        body += ['\\bottomrule','\\end{tabular}']
        (self.output/'tables'/f'{code}.tex').write_text('\n'.join(body)+'\n')
        write_json(self.output/'source_data'/f'{code}_provenance.json',dict(
            note=note, sources=list(self.artifacts.values()),
            checkpoint_sha256=self.checkpoints, dataset_sha256=self.dataset_sha256,
            training_checkpoint_sha256={f'{m}{e}':v for (m,e),v in self.training_shas.items()},
            scope='All sources read by this stage; row-level source fields narrow the selection when present'))
        self.table_index.append(dict(id=code,title=title,note=note,rows=len(rows),
                                     available=not all(r.get('status')=='unavailable' for r in rows)))

    def figure(self, code, title, rows, draw, sources=(), note=''):
        rows = list(rows)
        if not rows:
            self.figure_index.append(dict(id=code,title=title,status='unavailable',reason=note or 'no verified data'))
            return
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white',
                             'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,
                             'axes.labelsize':10,'lines.linewidth':1.6,'pdf.fonttype':42,
                             'svg.fonttype':'none','savefig.dpi':300})
        save_csv(self.output/'source_data'/f'{code}_plot_data.csv',rows)
        fig = draw(plt,rows)
        fig.suptitle(title, fontsize=12)
        if note:
            fig.text(.02,.01,note,fontsize=8,wrap=True)
        fig.tight_layout(rect=(0,.06,1,.95))
        for extension in ('png','pdf'):
            fig.savefig(self.output/'figures'/f'{code}.{extension}',dpi=300)
        plt.close(fig)
        write_json(self.output/'source_data'/f'{code}_provenance.json',dict(
            sources=([self.artifacts.get(str(self.resolve(s)),dict(path=str(s))) for s in sources]
                     if sources else list(self.artifacts.values())),
            checkpoint_sha256=self.checkpoints, dataset_sha256=self.dataset_sha256,
            training_checkpoint_sha256={f'{m}{e}':v for (m,e),v in self.training_shas.items()},
            note=note,data=f'{code}_plot_data.csv'))
        self.figure_index.append(dict(id=code,title=title,status='generated',note=note))


def scan(archive):
    found=[]
    for filename,kind in KINDS.items():
        for path in archive.root.rglob(filename):
            if '07_paper_results' in path.relative_to(archive.root).parts:
                continue
            try:
                s=read_json(path)
                if not isinstance(s,dict):
                    continue
                reason=complete_summary(kind,s,path,archive.root)
            except (ValueError,OSError) as exc:
                s,reason={},str(exc)
            item=dict(kind=kind,path=str(path.resolve()),checkpoint_sha256=s.get('checkpoint_sha256'),
                      mode=s.get('mode'),eligible=reason is None,reason=reason)
            archive.inventory.append(item)
            if reason is None:
                found.append((kind,path,s))
    return found


def training_history(directory):
    """Only explicit epochs; never interpret an unlabelled scalar step as epoch."""
    points=[]
    for path in sorted(set(directory.rglob('*.json')) | set(directory.rglob('*.jsonl'))):
        if path.stat().st_size > 50_000_000:
            continue
        for line in path.read_text(errors='replace').splitlines():
            try:
                row=json.loads(line)
            except ValueError:
                continue
            if not isinstance(row,dict) or number(row.get('epoch')) is None:
                continue
            epoch=int(row['epoch'])
            metrics={}
            for key,value in row.items():
                if number(value) is None:
                    continue
                if key.endswith('/mAP') or key == 'mAP': metrics['ap50']=float(value)
                elif key.endswith('/AP50') or key=='AP50': metrics.setdefault('ap50',float(value))
                elif 'recall' in key.lower(): metrics['recall:'+key]=float(value)
                elif key=='loss': metrics['loss']=float(value)
            if metrics:
                points.append(dict(epoch=epoch,source=str(path),precision='logged',**metrics))
    # Text Epoch(val) is authoritative about epoch when scalar logs only have step.
    for path in sorted(directory.rglob('*.log')):
        for line in path.read_text(errors='replace').splitlines():
            match=re.search(r'Epoch\((val|train)\)\s*\[(\d+)\]',line)
            if not match: continue
            metrics={}
            for key,value in re.findall(r'([\w/]+):\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)',line):
                if key.endswith('/mAP') or key=='mAP': metrics['ap50']=float(value)
                elif key.endswith('/AP50') or key=='AP50': metrics.setdefault('ap50',float(value))
                elif 'recall' in key.lower(): metrics['recall:'+key]=float(value)
                elif key=='loss' and match[1]=='train': metrics['loss']=float(value)
            if metrics: points.append(dict(epoch=int(match[2]),source=str(path),precision='text_logged',**metrics))
    return points


def consolidate_history(points):
    result=[]
    for epoch in sorted({p['epoch'] for p in points}):
        subset=[p for p in points if p['epoch']==epoch]
        row=dict(epoch=epoch,sources=';'.join(sorted({p['source'] for p in subset})))
        for key in sorted({k for p in subset for k in p if k not in ('epoch','source','precision')}):
            # Prefer explicit-epoch scalar records over rounded text for the same metric.
            values=[p[key] for p in subset if key in p and p['precision']=='logged']
            if not values: values=[p[key] for p in subset if key in p]
            if key=='loss':
                row['loss']=sum(values)/len(values)
                row['loss_definition']='mean of logged values in epoch, not full-batch mean'
            elif max(values)-min(values)>1e-10:
                row[key]=None
                row[key+'_conflict']=json.dumps(sorted(set(values)))
            else: row[key]=values[0]
        result.append(row)
    return result


def histories(archive, domain_summaries):
    directories=set()
    main=archive.root/'01_main_runs'
    if main.exists(): directories.update(main/p.relative_to(main).parts[0]
                                        for p in main.rglob('*.py') if len(p.relative_to(main).parts)>1)
    candidates=defaultdict(list)
    configs={}
    for directory in sorted(directories):
        for path in sorted(directory.rglob('*.py')):
            try:
                cfg=read_config(path)
                model,epochs=config_identity(cfg)
            except (SyntaxError,ValueError): continue
            archive.inventory.append(dict(kind='training_config',path=str(path),
                eligible=bool(model and epochs in (12,24)),model=model,epochs=epochs,
                reason=None if model and epochs in (12,24) else
                'not an unambiguous resolved core configuration (may be exploratory/inherited)'))
            if model and epochs in (12,24):
                role=f'training_{model}{epochs}'
                candidates[role].append(str(directory))
                configs[str(directory)]=path,cfg
    # These explicitly identified 24e checkpoints bind to their actual run folders.
    for label,s in domain_summaries.items():
        parent=archive.resolve(s['checkpoint']).parent
        if parent.is_dir() and list(parent.glob('*.py')):
            role=f'training_{label}24'
            archive.overrides.setdefault(role,str(parent))
            candidates[role].append(str(parent))
    selected={}
    rows=[]
    for epochs in (12,24):
        for model in MODELS:
            role=f'training_{model}{epochs}'
            explicit=archive.overrides.get(role)
            if explicit and archive.resolve(explicit).is_dir(): candidates[role].append(str(archive.resolve(explicit)))
            directory=archive.choose(role,candidates[role])
            if directory is None:
                rows.append(dict(model=model,epochs=epochs,status='missing_or_ambiguous'))
                continue
            if 'smoke' in str(directory).lower() or failure_reason(directory/'run',archive.root):
                archive.issues.append(f'{role}: selected training directory is failed/smoke; excluded')
                rows.append(dict(model=model,epochs=epochs,status='excluded_failed_or_smoke'))
                continue
            points=consolidate_history(training_history(directory))
            if not points:
                rows.append(dict(model=model,epochs=epochs,status='no_explicit_epoch_metrics',source=str(directory)))
                continue
            if any('ap50_conflict' in p for p in points):
                archive.issues.append(f'{role}: conflicting epoch AP records; no run result selected')
                save_csv(archive.output/'source_data'/f'training_{model}_{epochs}_conflict.csv',points)
                rows.append(dict(model=model,epochs=epochs,status='conflicting_AP_logs',source=str(directory)))
                continue
            cfg_path,cfg=configs.get(str(directory),(None,{}))
            if cfg_path: archive.use(cfg_path,category='training_config')
            for p in points:
                for src in p['sources'].split(';'): archive.use(src,category='training_log')
            save_csv(archive.output/'source_data'/f'training_{model}_{epochs}.csv',points)
            valid=[p for p in points if number(p.get('ap50')) is not None and p['epoch']<=epochs]
            if not valid:
                rows.append(dict(model=model,epochs=epochs,status='no_unambiguous_AP50',source=str(directory)))
                continue
            best=max(valid,key=lambda p:p['ap50'])
            checkpoint=[p for p in directory.glob('*.pth')
                        if re.search(r'(?:^|_)epoch_'+str(best['epoch'])+r'\.pth$',p.name)]
            identities={file_digest(p) for p in checkpoint}
            identity=next(iter(identities)) if len(identities)==1 else None
            if identity is None:
                archive.issues.append(f'{role}: logged best epoch {best["epoch"]} has no unique existing '
                                      'checkpoint identity; AP excluded from formal T01 column')
            else:
                selected[model,epochs]=points
                archive.training_shas[model,epochs]=identity
                for p in checkpoint:
                    archive.use(p,checkpoint=identity,category='historical_checkpoint_hash_only')
            rows.append(dict(model=model,epochs=epochs,best_epoch=best['epoch'],
                             ap50=best['ap50'] if identity else None,
                             historical_logged_ap50=best['ap50'],
                             checkpoint_sha256=identity,source=best['sources'],
                             seed=cfg.get('randomness',{}).get('seed','unknown'),
                             status=('historical_best_with_existing_weight' if identity else
                                     'log_only_weight_identity_unverified')+'; training controls not verified equal'))
    archive.table('T01','Eight core training experiments',rows,
                  'Historical logged best per run. Not substituted for the separately evaluated 24e checkpoint. '
                  'Loss is the mean of recorded log points; missing epochs are never filled.')
    return selected


def official_matching():
    """Execute unchanged repository NumPy functions only, without importing models."""
    import numpy as np
    space=dict(np=np,Counter=Counter)
    paths=[(ROOT/'mmdet/evaluation/functional/bbox_overlaps.py','bbox_overlaps'),
           (ROOT/'mmdet/evaluation/functional/mean_ap.py','tpfp_default'),
           (ROOT/'tools/analysis_tools/analyze_auxdet_quality.py','final_errors')]
    for path,name in paths:
        tree=ast.parse(path.read_text())
        node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),space)
    space['iou_matrix']=lambda boxes,gt: space['bbox_overlaps'](boxes,gt,use_legacy_coordinate=True)
    def match(ann,dets,threshold):
        normal={k:np.asarray(v,dtype=np.float32 if 'bbox' in k else np.int64).reshape(
                    (-1,4) if 'bbox' in k else (-1,)) for k,v in ann.items()}
        boxes=np.asarray(dets,dtype=np.float32).reshape(-1,5)
        if not np.isfinite(boxes).all() or (boxes[:,2:4]<boxes[:,:2]).any():
            raise ValueError('Invalid cached predictions')
        if any(np.any(normal.get(k,[])!=0) for k in ('labels','labels_ignore')):
            raise ValueError('Only original single-class Target cache supported')
        return space['final_errors'](normal,boxes,threshold,matcher=space['tpfp_default'])
    return match


def candidate_groups(record,stats):
    a,d=stats['A'],stats['D']
    groups=[]
    if d['fn']<a['fn'] and d['fp']<=a['fp']: groups.append('fewer_misses')
    if d['fp']<a['fp'] and d['fn']<=a['fn']: groups.append('fewer_false_positives')
    if d['fn']>a['fn'] or d['fp']>a['fp']: groups.append('degraded_or_tradeoff')
    # Equal counts alone do not establish equivalent target detections.
    if all((s['tp'],s['fp'],s['fn'],s['matched'])==(a['tp'],a['fp'],a['fn'],a['matched'])
           for s in stats.values()): groups.append('similar_counts_and_matches')
    if any((b[2]-b[0]+1)*(b[3]-b[1]+1)<64 for b in record['ann']['bboxes']):
        groups.append('tiny_targets')
    if record.get('view') in ('Air','Land','Space'): groups.append('platform_'+record['view'])
    return groups


def select_cases(candidates,limit=24,seed=42):
    # 4 each for five categories, plus 2 Air/1 Land/1 Space = 24 at default.
    quotas=dict(fewer_misses=4,fewer_false_positives=4,degraded_or_tradeoff=4,
                similar_counts_and_matches=4,tiny_targets=4,platform_Air=2,platform_Land=1,platform_Space=1)
    order=list(quotas)
    buckets={g:sorted((r for r in candidates if g in r['groups']),key=lambda r:
                     hashlib.sha256(f'{seed}:{r["image_id"]}'.encode()).hexdigest()) for g in order}
    selected,used=[],set()
    counts=Counter()
    while len(selected)<limit:
        progress=False
        for g in order:
            if len(selected)>=limit: break
            if counts[g]>=quotas[g]: continue
            r=next((r for r in buckets[g] if r['image_id'] not in used),None)
            if r is None: continue
            selected.append(dict(r,selected_group=g))
            counts[g]+=1; used.add(r['image_id']); progress=True
        if not progress: break
    # Do not silently fill empty deterioration/platform strata with improvements.
    return selected,[dict(group=g,candidates=len(buckets[g]),quota=quotas[g],selected=counts[g]) for g in order]


def image_path(archive,record,data_root):
    original=Path(record['img_path'])
    if original.is_file(): return original
    candidate=Path(data_root)/'VOC2007/PNGImages'/f'{record["image_id"]}.png'
    if not candidate.is_file(): raise FileNotFoundError(candidate)
    return candidate


def draw_case(archive,record,selection,match,threshold,data_root):
    from PIL import Image,ImageDraw,ImageFont
    path=image_path(archive,record,data_root)
    original=Image.open(path).convert('RGB')
    if original.size!=(record['width'],record['height']):
        raise ValueError(f'Original image dimensions disagree with cache: {path}')
    font=ImageFont.truetype('DejaVuSans.ttf',max(14,original.width//60)) if _has_font() else ImageFont.load_default()
    w,h=original.size
    margin=max(40,h//20)
    canvas=Image.new('RGB',(2*w,3*(h+margin)),'white')
    models=[None,'GT','A','B','C','D']
    annotations=[]
    for panel,label in enumerate(models):
        tile=original.copy(); draw=ImageDraw.Draw(tile)
        stats=match(record['ann'],record['predictions'][label],threshold) if label in MODELS else None
        for i,box in enumerate(record['ann']['bboxes']):
            if label=='GT': draw.rectangle(box,outline='#0072B2',width=3)
            elif stats is not None and i not in stats['matched']:
                dashed_rectangle(draw,box,'#FFDD00',3)
        for box in record['ann']['bboxes_ignore']:
            if label is not None: draw.rectangle(box,outline='#999999',width=2)
        if stats is not None:
            for p in stats['predictions']:
                color=('#009E40' if p['category']=='tp' else '#999999' if
                       p['category']=='ignored_prediction' else '#E02020')
                draw.rectangle(p['bbox'].tolist(),outline=color,width=3)
                x,y=p['bbox'][:2]
                text=f'{p["score"]:.2f} IoU={p["best_iou"]:.2f}'
                draw.text((max(0,float(x)),max(0,float(y)-18)),text,fill=color,font=font)
            annotations.append(dict(model=label,**{k:stats[k] for k in
                               ('tp','fp','fn','background_fp','localization_fp','duplicate_fp')}))
        title='Original' if label is None else 'Ground Truth (blue)' if label=='GT' else (
            MODELS[label]+f'  TP={stats["tp"]} FP={stats["fp"]} FN={stats["fn"]}')
        x,y=(panel%2)*w,(panel//2)*(h+margin)
        canvas.paste(tile,(x,y+margin))
        ImageDraw.Draw(canvas).text((x+8,y+6),title,fill='black',font=font)
    filename=f'{selection["selected_group"]}_{record["image_id"]}'
    # Image ID may include a nested split path; avoid creating arbitrary directories.
    filename=re.sub(r'[^\w.-]','_',filename)
    canvas.save(archive.output/'07_detection_cases'/f'{filename}.png',dpi=(300,300))
    archive.use(path,category='selected_original_image')
    return dict(image_id=record['image_id'],view=record.get('view'),band_type=record.get('band_type'),
                threshold=threshold,selected_group=selection['selected_group'],
                source_image=str(path),image_sha256=file_digest(path),
                file=f'{filename}.png',models=annotations)


def _has_font():
    from PIL import ImageFont
    try: ImageFont.truetype('DejaVuSans.ttf',14); return True
    except OSError: return False


def dashed_rectangle(draw,box,fill,width):
    x1,y1,x2,y2=map(float,box)
    for start,end,horizontal,fixed in ((x1,x2,True,y1),(x1,x2,True,y2),
                                        (y1,y2,False,x1),(y1,y2,False,x2)):
        pos=start
        while pos<=end:
            stop=min(pos+8,end)
            draw.line((pos,fixed,stop,fixed) if horizontal else (fixed,pos,fixed,stop),fill=fill,width=width)
            pos+=13


def line_plot(xkey,ykey,groupkey,percent=False,gaps=False):
    def draw(plt,rows):
        import numpy as np
        fig,ax=plt.subplots(figsize=(7,4))
        for index,group in enumerate(dict.fromkeys(r[groupkey] for r in rows)):
            points=sorted([r for r in rows if r[groupkey]==group],key=lambda r:float(r[xkey]))
            x,y=[],[]
            for point in points:
                value=number(point.get(ykey))
                if value is None: continue
                xx=float(point[xkey])
                if gaps and x and xx>x[-1]+1:
                    x.append(np.nan); y.append(np.nan)
                x.append(xx); y.append(value*(100 if percent else 1))
            if x:
                label=MODELS.get(str(group),str(group))
                color=COLORS.get(str(group)[:1],list(COLORS.values())[index%4])
                ax.plot(x,y,label=label,color=color,marker='o' if gaps else None,markersize=3)
        ax.set(xlabel=xkey,ylabel=ykey+(' (%)' if percent else ''))
        ax.grid(alpha=.2); ax.legend(fontsize=8)
        return fig
    return draw


def bar_plot(xkey,ykeys,percent=False,labels=None):
    def draw(plt,rows):
        import numpy as np
        fig,ax=plt.subplots(figsize=(max(6,min(12,len(rows)*.6)),4))
        x=np.arange(len(rows)); width=.8/len(ykeys)
        for i,key in enumerate(ykeys):
            values=[number(r.get(key)) for r in rows]
            colors=[COLORS.get(str(r.get('model','')),list(COLORS.values())[i%4]) for r in rows]
            ax.bar(x+(i-(len(ykeys)-1)/2)*width,
                   [np.nan if v is None else v*(100 if percent else 1) for v in values],
                   width,label=labels[i] if labels else key,color=colors)
        ax.set_xticks(x); ax.set_xticklabels([MODELS.get(str(r[xkey]),str(r[xkey])) for r in rows],
                                           rotation=25,ha='right')
        ax.set_ylim(bottom=0)
        ax.set_ylabel('Percent (%)' if percent else 'Value')
        if len(ykeys)>1: ax.legend(fontsize=8)
        ax.grid(axis='y',alpha=.2)
        return fig
    return draw


def required_sources(archive,domain_dir,complexity_dir):
    domain_dir=archive.resolve(domain_dir); complexity_dir=archive.resolve(complexity_dir)
    if failure_reason(domain_dir/'comparison_manifest.json',archive.root):
        raise ValueError('Pinned domain comparison belongs to a failed run')
    dm=archive.json(domain_dir/'comparison_manifest.json')
    cm=archive.json(complexity_dir/'complexity_sources.json')
    if set(dm['checkpoint_sha256'])!=set(MODELS) or cm['checkpoint_sha256']!=dm['checkpoint_sha256']:
        raise ValueError('Pinned domain/complexity model checkpoint fingerprints disagree')
    summaries={}
    for model,path in dm['inputs'].items():
        p=archive.resolve(path)/'domain_summary.json'
        s=archive.json(p,dm['checkpoint_sha256'][model])
        reason=complete_summary('domain',s,p,archive.root)
        if reason: raise ValueError(f'Pinned domain {model}: {reason}')
        if dm.get('input_summaries_sha256',{}).get(model) and file_digest(p)!=dm['input_summaries_sha256'][model]:
            raise ValueError('Pinned source domain summary hash changed')
        if s['checkpoint_sha256']!=dm['checkpoint_sha256'][model]:
            raise ValueError('Checkpoint fingerprint mismatch')
        summaries[model]=s
    if len({s['dataset_sha256'] for s in summaries.values()})!=1:
        raise ValueError('Pinned domain summaries use different data')
    archive.checkpoints=dm['checkpoint_sha256']
    archive.dataset_sha256=summaries['A']['dataset_sha256']
    cache=archive.use(domain_dir/'paired_predictions.jsonl.gz')
    if file_digest(cache)!=dm['paired_predictions_sha256']:
        raise ValueError('Paired prediction cache SHA256 mismatch')
    metrics=archive.csv(domain_dir/'four_model_metrics.csv')
    for row in metrics:
        if not row.get('group_type') and row.get('size_group'):
            row['group_type']='size'; row['group']=row['size_group']
    overall=[r for r in metrics if r.get('group_type')=='overall']
    if len(overall)!=4 or {r['model'] for r in overall}!=set(MODELS):
        raise ValueError('Need exactly four pinned overall rows')
    for r in overall:
        if abs(float(r['ap50'])-summaries[r['model']]['overall']['ap50'])>1e-9:
            raise ValueError('Pinned table no longer agrees with source summary AP')
    complexity=archive.csv(complexity_dir/'four_model_complexity.csv')
    if len(complexity)!=4 or {r['model'] for r in complexity}!=set(MODELS):
        raise ValueError('Need exactly four pinned complexity rows')
    for r in complexity:
        if number(r.get('full_model_flops')) is not None:
            archive.issues.append('Complexity source contains full_model_flops; paper still only uses nn-module MACs.')
        official=next(x for x in overall if x['model']==r['model'])
        if abs(float(r['ap50'])-float(official['ap50']))>1e-9:
            raise ValueError('Complexity performance differs from pinned domain performance')
    return summaries,metrics,complexity,cache


def optional_sources(archive,found,summaries):
    selected={}
    candidates=defaultdict(list)
    lookup={str(path.resolve()):(kind,s) for kind,path,s in found}
    known={s['checkpoint_sha256']:k for k,s in summaries.items()}
    for kind,path,s in found:
        if kind=='routing' and s['checkpoint_sha256']==summaries['D']['checkpoint_sha256']:
            candidates['routing_'+s['mode']].append(path)
        elif kind=='branch' and s['checkpoint_sha256']==summaries['D']['checkpoint_sha256']:
            candidates['branch_'+s['mode']].append(path)
        elif kind=='quality':
            label=known.get(s['checkpoint_sha256'])
            if label in ('C','D'): candidates['quality_'+label+'24'].append(path)
            else:
                # Bind a historical 12e ablation to an actually hashed training
                # checkpoint, not to a directory name or an epoch_12 filename.
                for m in ('C','D'):
                    if archive.training_shas.get((m,12))==s['checkpoint_sha256']:
                        candidates['quality_'+m+'12'].append(path)
        elif kind=='other' and s['checkpoint_sha256']==summaries['D']['checkpoint_sha256']:
            if s.get('rahmoe_eval_bypass') is True or s.get('runtime_overrides',{}).get('rahmoe_eval_bypass') is True:
                candidates['moe_bypass'].append(path)
    for role in ('routing_dynamic','routing_uniform','branch_S0','branch_S1','branch_S2',
                 'quality_C12','quality_D12','quality_C24','quality_D24','moe_bypass'):
        path=archive.choose(role,candidates[role])
        if path:
            kind,s=lookup[str(path)]
            archive.use(path,s['checkpoint_sha256'],category=kind)
            selected[role]=(path,s)
    for first,second in (('routing_dynamic','routing_uniform'),('branch_S1','branch_S2')):
        if first in selected and second in selected:
            a,b=selected[first][1],selected[second][1]
            if any(a.get(key)!=b.get(key) for key in ('checkpoint_sha256','dataset_sha256','test_cfg','evaluator','pipeline')):
                archive.issues.append(f'{first}/{second}: different recorded checkpoint, data or inference settings; '
                                      'kept as separate observations, not an ablation delta')
    return selected


def optional_path(archive,source,filename):
    path,s=source
    local=path.parent/filename
    if local.is_file(): return local
    # Quality tool has separate quality/errors output directories in manifest.
    for directory in s.get('outputs',{}).values():
        candidate=archive.resolve(directory)/filename
        if candidate.is_file(): return candidate
    return None


def make_tables(archive,summaries,metrics,complexity,selected):
    overall=[dict(r,checkpoint_sha256=summaries[r['model']]['checkpoint_sha256'])
             for r in metrics if r.get('group_type')=='overall']
    archive.table('T02','Four-model official validation metrics',overall,
                  'All final post-NMS detections at original configured threshold. '
                  'Source is the pinned domain comparison, not historical best epochs.')
    fusion=[]; ablation=[]
    for role,source in selected.items():
        path,s=source; sha=s['checkpoint_sha256']
        if role.startswith('quality_'):
            file=optional_path(archive,source,'fusion_ablation.csv')
            if file:
                pair=archive.csv(file,sha)
                ap={r['mode']:number(r.get('AP50_unrounded')) for r in pair}
                delta=100*(ap['D0']-ap['D1']) if all(ap.get(k) is not None for k in ('D0','D1')) else None
                for row in pair:
                    fusion.append(dict(experiment=role,source=str(file),fusion_on_minus_off_pp=delta,**row))
        elif role.startswith('routing_') or role.startswith('branch_'):
            file=optional_path(archive,source,'routing_ablation.csv' if role.startswith('routing_') else 'branch_ablation.csv')
            if file:
                for row in archive.csv(file,sha): ablation.append(dict(row, source_experiment=row.get("experiment", ""), experiment=role, source=str(file)))
        elif role=='moe_bypass':
            official=s.get('official_metrics',{})
            ap=s.get('AP50_unrounded',official.get('pascal_voc/mAP'))
            if number(ap) is not None:
                ablation.append(dict(experiment=role,AP50_unrounded=ap,recall=s.get('recall'),
                                     checkpoint_sha256=sha,source=str(path)))
    archive.table('T03','Quality score fusion ablations',fusion,
                  'Paired inference modes of the same checkpoint. D0=fusion on, D1=off. '
                  'Historic 12e sources require explicit identity selection; no epoch inferred from filename.')
    # Deltas only inside shared dataset hash + checkpoint identity; no cross-tool hash assumptions.
    for row in ablation:
        row['comparability']='compare only within same checkpoint and dataset fingerprint; cross-tool scope may differ'
    by_role={r['experiment']:r for r in ablation}
    for left,right in (('routing_dynamic','routing_uniform'),('branch_S1','branch_S2')):
        if left in by_role and right in by_role:
            a,b=selected[left][1],selected[right][1]
            if all(a.get(k) is not None and a.get(k)==b.get(k)
                   for k in ('checkpoint_sha256','dataset_sha256','test_cfg','evaluator','pipeline')):
                ap1,ap2=number(by_role[left].get('AP50_unrounded')),number(by_role[right].get('AP50_unrounded'))
                if ap1 is not None and ap2 is not None:
                    by_role[left]['paired_delta_pp']=100*(ap1-ap2)
                    by_role[left]['paired_comparison']=left+' minus '+right
    archive.table('T04','MoE inference ablations',ablation,
                  'S1 retains shared + projection bias; S2 routed + projection bias. '
                  'Neither equals whole-MoE bypass. No branch ranking from gamma magnitude.')
    for code,kind,title in (('T05','view','Performance by platform'),('T06','band_type','Performance by band'),
                            ('T07','size','Performance by GT size')):
        archive.table(code,title,[r for r in metrics if r.get('group_type')==kind],
                      'Official per-group AP, not averaged to reconstruct overall AP. '
                      'SWIR has a very small sample; size AP uses original scale_ranges semantics.')
    compact=[]; modules=[]
    for r in complexity:
        compact.append(dict(model=r['model'],params_m=float(r['params'])/1e6,
                            conv_linear_gmacs=float(r['conv_linear_macs'])/1e9,
                            ap50=float(r['ap50']),recall=float(r['recall']),
                            input_shape=r['input_shape'],checkpoint_sha256=summaries[r['model']]['checkpoint_sha256']))
        for module in ('quality_head','rahmoe','p2_down','p2_up','p2_res_scale','router','shared_expert',
                       *[f'routed_expert_{i}' for i in range(4)],'routed_out_proj'):
            params=number(r.get(module+'_params'))
            macs=number(r.get(module+'_module_macs'))
            modules.append(dict(model=r['model'],module=module,
                                params_m=params/1e6 if params is not None else None,
                                conv_linear_gmacs=macs/1e9 if macs is not None else None,
                                scope='inclusive descendants; overlapping rows must not be summed'))
    archive.table('T08','Parameters and counted Conv/Linear operations',compact,
                  'M=10^6 parameters; G=10^9 module Conv/Linear MACs. These are not complete GFLOPs.')
    archive.table('T09','Added module breakdown',modules,
                  'Submodules overlap their parents. Blank MACs for scalar/residual operations are uncounted, not zero.')
    return overall,fusion,ablation,compact


def make_figures(archive,training,metrics,complexity,selected,domain_dir,summaries):
    sources=[domain_dir/'four_model_metrics.csv']
    for epochs,code in ((12,'F01'),(24,'F02')):
        points=[dict(model=model,epoch=p['epoch'],ap50=p['ap50'])
                for (model,e),history in training.items() if e==epochs for p in history
                if number(p.get('ap50')) is not None and p['epoch']<=epochs]
        archive.figure(code,f'{epochs}-epoch training: validation AP50',points,
                       line_plot('epoch','ap50','model',True,True),
                       sources=[src for (m,e),ps in training.items() if e==epochs for p in ps
                                for src in p['sources'].split(';')],
                       note='Observed epochs only; no smoothing. Missing curves indicate missing verified logs.')
    recall=[]; loss=[]
    for (model,epochs),history in training.items():
        for p in history:
            if p['epoch']>epochs: continue
            for key in p:
                if key.startswith('recall:') and number(p[key]) is not None:
                    recall.append(dict(series=f'{model}-{epochs}e-{key[7:]}',epoch=p['epoch'],recall=p[key]))
            if number(p.get('loss')) is not None:
                loss.append(dict(series=f'{model}-{epochs}e',epoch=p['epoch'],loss=p['loss']))
    archive.figure('F03','Logged recall curves',recall,line_plot('epoch','recall','series',True,True),
                   note='Only explicitly named logged recall; definitions may differ and remain in legend.')
    archive.figure('F04','Logged training loss',loss,line_plot('epoch','loss','series',False,True),
                   note='Mean of recorded log points per epoch, not a reconstructed training loss.')
    route=selected.get('routing_dynamic')
    for code,filename,keys,title in (
            ('F05','expert_usage.csv',['mean_gate','top1_fraction'],'Expert average weights and Top-1 frequency'),
            ('F06','target_background_gates.csv',['target_mean','background_mean'],'GT-region and background gates')):
        file=optional_path(archive,route,filename) if route else None
        rows=archive.csv(file,route[1]['checkpoint_sha256']) if file else []
        archive.figure(code,title,rows,bar_plot('expert',keys,True),[file] if file else [],
                       'Dynamic routing only. Association with image content is not evidence of metadata causation.')
    branches=[]
    for role in ('branch_S0','branch_S1','branch_S2'):
        source=selected.get(role)
        file=optional_path(archive,source,'branch_feature_stats.csv') if source else None
        if file:
            branches.extend(dict(row,experiment=role) for row in archive.csv(file,source[1]['checkpoint_sha256'])
                            if row['scope']=='active_mode' and row['region']=='valid')
    archive.figure('F07','Observed active-mode residual RMS',branches,
                   bar_plot('experiment',['shared_rms','routed_rms','bias_rms','total_rms']),
                   note='Post-scaling and projection contributions; shared projection bias counted separately.')
    # Prefer the final-model Quality analysis only; do not silently substitute another model.
    quality=selected.get('quality_D24')
    for code,filename,title in (('F08','quality_iou_correlation.csv','Quality/IoU association'),
                                ('F09','quality_by_iou.csv','Scores by actual IoU bin'),
                                ('F10','pr_curve.csv','Official PR: Quality fusion on/off'),
                                ('F11','matched_recall_precision.csv','Precision difference at matched recall')):
        file=optional_path(archive,quality,filename) if quality else None
        rows=archive.csv(file,quality[1]['checkpoint_sha256']) if file else []
        if code=='F08':
            rows=[r for r in rows if r['group']=='all_valid_excluding_ignored' and r['p_stratum']=='all_p']
            draw=bar_plot('score',['pearson','spearman'])
            # Correlations may be negative; use their natural [-1,1] range.
            original=draw
            def draw(plt,rr,original=original):
                fig=original(plt,rr); fig.axes[0].set_ylim(-1,1); return fig
        elif code=='F09':
            rows=[r for r in rows if r['score']=='q']; draw=bar_plot('iou_bin',['mean','median'])
        elif code=='F10': draw=line_plot('recall','precision','mode')
        else:
            rows=[r for r in rows if number(r.get('precision_delta_D0_minus_D1')) is not None]
            rows=[dict(r,precision_delta_pp=100*float(r['precision_delta_D0_minus_D1'])) for r in rows]
            def draw(plt,rr):
                fig,ax=plt.subplots(figsize=(7,4))
                ax.plot([float(r['target_recall'])*100 for r in rr],[r['precision_delta_pp'] for r in rr])
                ax.axhline(0,color='gray',linewidth=.8); ax.set(xlabel='Target recall (%)',ylabel='Precision delta (pp)')
                return fig
        archive.figure(code,title,rows,draw,[file] if file else [],
                       'Cached official PR only; no new AP evaluation. Matched recall tolerance is from source manifest.')
    overall=[r for r in metrics if r.get('group_type')=='overall']
    archive.figure('F12','Four-model detections and errors',overall,
                   bar_plot('model',['tp','fp','fn','background_fp','localization_fp','duplicate_fp']),sources,
                   'All configured final detections; not the display threshold of detection cases.')
    joint=[r for r in metrics if r.get('group_type')=='view_band' and r['model']=='A']
    def joint_draw(plt,rr):
        import numpy as np
        labels=[json.loads(r['group']) for r in rr]
        views=sorted({x[0] for x in labels}); bands=sorted({x[1] for x in labels})
        grid=np.zeros((len(views),len(bands)),int)
        for r,(v,b) in zip(rr,labels): grid[views.index(v),bands.index(b)]=int(r['images'])
        fig,ax=plt.subplots(figsize=(6,4)); ax.imshow(grid,cmap='Blues',vmin=0)
        ax.set_xticks(range(len(bands))); ax.set_xticklabels(bands)
        ax.set_yticks(range(len(views))); ax.set_yticklabels(views)
        for i in range(len(views)):
            for j in range(len(bands)): ax.text(j,i,str(grid[i,j]),ha='center',va='center',color='black')
        return fig
    archive.figure('F13','Platform and spectral band image counts',joint,joint_draw,sources,
                   'One image is counted once; platform and band association is not independent evidence.')
    gt_file=archive.resolve(summaries['A']['output'])/'gt_size_distribution.csv'
    gt=archive.csv(gt_file,summaries['A']['checkpoint_sha256']) if gt_file.exists() else []
    gt=[r for r in gt if str(r.get('ignored')).lower() not in ('true','1')]
    def size_draw(plt,rr):
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        axes[0].hist([float(r['sqrt_area']) for r in rr],bins=40,color=COLORS['A'])
        axes[0].set(xlabel='sqrt(VOC +1 area), original pixels',ylabel='Normal GT count')
        axes[1].hist([float(r['relative_area']) for r in rr],bins=40,color=COLORS['A'])
        axes[1].set(xlabel='Area / original image area',ylabel='Normal GT count')
        return fig
    archive.figure('F14','Original-coordinate GT size distribution',gt,size_draw,[gt_file] if gt_file.exists() else [])
    by_domain=[r for r in metrics if r.get('group_type') in ('view','band_type','size')]
    def domain_draw(plt,rr):
        import numpy as np
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        for ax,kind in zip(axes,('view','band_type','size')):
            subset=[r for r in rr if r['group_type']==kind]
            names=list(dict.fromkeys(r.get('group') or r.get('size_group') for r in subset))
            for i,model in enumerate(MODELS):
                values=[]
                for name in names:
                    r=next((r for r in subset if r['model']==model and (r.get('group') or r.get('size_group'))==name),{})
                    v=number(r.get('ap50')); values.append(float('nan') if v is None else v*100)
                ax.bar(np.arange(len(names))+(i-1.5)*.18,values,.18,label=MODELS[model],color=COLORS[model])
            ax.set_xticks(range(len(names))); ax.set_xticklabels(names,rotation=35,ha='right')
            ax.set(ylabel='AP50 (%)',title=kind,ylim=(0,100))
        axes[0].legend(fontsize=7)
        return fig
    archive.figure('F15','AP50 by platform, band and target size',by_domain,domain_draw,sources,
                   'SWIR and large-target groups have very small samples; compare GT counts in tables.')
    changes=[]
    for kind in ('view','band_type','size'):
        base={r.get('group') or r.get('size_group'):r for r in metrics if r.get('group_type')==kind and r['model']=='A'}
        for r in metrics:
            name=r.get('group') or r.get('size_group')
            if r.get('group_type')==kind and r['model']=='D' and name in base:
                a,b=number(r.get('ap50')),number(base[name].get('ap50'))
                if a is not None and b is not None:
                    changes.append(dict(group=kind+':'+name,ap50_delta_pp=100*(a-b)))
    def delta_draw(plt,rr):
        fig,ax=plt.subplots(figsize=(10,4))
        ax.bar([r['group'] for r in rr],[r['ap50_delta_pp'] for r in rr],color=COLORS['D'])
        ax.axhline(0,color='black',linewidth=.8); ax.set_ylabel('D - A AP50 (pp)')
        ax.tick_params(axis='x',rotation=40); return fig
    archive.figure('F16','Final model minus Baseline by domain',changes,delta_draw,sources,
                   'Descriptive differences; not metadata causality or multi-seed significance.')
    def complexity_draw(plt,rr):
        fig,axes=plt.subplots(1,2,figsize=(9,4))
        for ax,key,label in ((axes[0],'params_m','Parameters (M)'),(axes[1],'conv_linear_gmacs','Conv/Linear GMACs')):
            ax.bar([MODELS[r['model']] for r in rr],[r[key] for r in rr],color=[COLORS[r['model']] for r in rr])
            ax.set_ylabel(label); ax.set_ylim(bottom=0); ax.tick_params(axis='x',rotation=25)
        return fig
    archive.figure('F17','Model parameters and counted operations',complexity,complexity_draw,
                   note='Module Conv/Linear MACs only; complete detector FLOPs unavailable.')
    def scatter(plt,rr):
        fig,ax=plt.subplots(figsize=(7,4))
        for r in rr:
            ax.scatter(r['conv_linear_gmacs'],r['ap50']*100,color=COLORS[r['model']],label=MODELS[r['model']])
            ax.annotate(r['model'],(r['conv_linear_gmacs'],r['ap50']*100),xytext=(5,5),textcoords='offset points')
        ax.set(xlabel='Counted Conv/Linear GMACs',ylabel='AP50 (%)'); ax.legend(fontsize=8)
        return fig
    archive.figure('F18','Accuracy versus counted operations',complexity,scatter,
                   note='Axes are zoomed to measured values; no speed or full-FLOPs claim.')


def build_cases(archive,cache,domain_dir,summaries,args):
    match=official_matching()
    for path in ('mmdet/evaluation/functional/mean_ap.py',
                 'mmdet/evaluation/functional/bbox_overlaps.py',
                 'tools/analysis_tools/analyze_auxdet_quality.py'):
        archive.use(ROOT/path,category='unchanged_matching_function_source')
    candidates=[]; ids=set(); gt=0
    totals={label:Counter() for label in MODELS}
    with gzip.open(cache,'rt',encoding='utf-8') as stream:
        for line in stream:
            r=json.loads(line)
            if r['image_id'] in ids: raise ValueError('Duplicate image ID in paired cache')
            ids.add(r['image_id']); gt+=len(r['ann']['bboxes'])
            if set(r['predictions'])!=set(MODELS): raise ValueError('Incomplete four-model prediction cache')
            stats={label:match(r['ann'],r['predictions'][label],args.threshold) for label in MODELS}
            for label,s in stats.items():
                totals[label].update({k:s[k] for k in ('tp','fp','fn','background_fp','localization_fp','duplicate_fp')})
            candidate=dict(image_id=r['image_id'],view=r.get('view'),band_type=r.get('band_type'),
                           groups=candidate_groups(r,stats),
                           **{label:{k:stats[label][k] for k in ('tp','fp','fn')} for label in MODELS})
            candidates.append(candidate)
    if len(ids)!=2000 or gt!=4884: raise ValueError(f'Paired cache incomplete: {len(ids)} images / {gt} GT')
    # Audit saved per-image deltas at the same display threshold; never use another threshold to select cases.
    by_id={r['image_id']:r for r in candidates}
    changes=archive.csv(domain_dir/'paired_per_image_changes.csv')
    audited=0
    for row in changes:
        if abs(float(row['threshold'])-args.threshold)>1e-8 or row['comparison']!='D-A': continue
        r=by_id[row['image_id']]
        for key in ('tp','fp','fn'):
            if r['D'][key]-r['A'][key]!=int(row[key+'_delta']):
                raise ValueError('Recomputed cache matching disagrees with saved same-threshold deltas')
        audited+=1
    if audited!=2000:
        archive.issues.append(f'Only {audited}/2000 same-threshold D-A saved delta rows; cases use recomputed matching.')
    selected,groups=select_cases(candidates,args.num_cases,args.seed)
    save_csv(archive.output/'07_detection_cases'/'case_group_counts.csv',groups)
    save_csv(archive.output/'07_detection_cases'/'all_image_threshold_counts.csv',[
        dict(image_id=r['image_id'],view=r['view'],band_type=r['band_type'],model=m,threshold=args.threshold,
             **r[m]) for r in candidates for m in MODELS])
    wanted={r['image_id']:r for r in selected}; case_rows=[]
    with gzip.open(cache,'rt',encoding='utf-8') as stream:
        for line in stream:
            record=json.loads(line)
            if record['image_id'] in wanted:
                selection=wanted[record['image_id']]
                try:
                    result=draw_case(archive,record,selection,match,args.threshold,args.data_root)
                    case_rows.append(result)
                except (FileNotFoundError,OSError) as exc:
                    archive.issues.append(f'Case {record["image_id"]} image unavailable: {exc}')
    write_json(archive.output/'07_detection_cases'/'case_manifest.json',dict(
        threshold=args.threshold,iou=.5,legacy_coordinate=True,seed=args.seed,
        rule='Fixed quotas, priority order then SHA256(seed:image_id), unique image IDs; no favorable-only fallback',
        requested=args.num_cases,selected=len(selected),rendered=len(case_rows),groups=groups,cases=case_rows,
        checkpoint_sha256={k:s['checkpoint_sha256'] for k,s in summaries.items()},
        note='Display threshold comparison, not equal Recall and not full AP50 evaluation. '
             'Matched target identities and counts define similarity; boxes need not be identical.'))
    return groups,totals


def metadata_audit(archive):
    pattern=re.compile(r'mc_study_meta_s42_12e|film_comparison_film_s42_12e|metadata|film|(?:^|_)meta(?:_|$)',re.I)
    entries=[]
    search=archive.root/'01_main_runs'
    roots=[search,archive.root/'02_ablation']
    for root in roots:
        if not root.exists(): continue
        for directory in sorted({p for p in root.rglob('*') if p.is_dir() and pattern.search(p.name)}):
            configs=[]
            for path in sorted(directory.glob('*.py')):
                try:
                    cfg=read_config(path)
                    configs.append(dict(path=str(path),sha256=file_digest(path),
                         model=cfg.get('model'),train_cfg=cfg.get('train_cfg'),
                         randomness=cfg.get('randomness'),load_from=cfg.get('load_from'),
                         param_scheduler=cfg.get('param_scheduler'),
                         unresolved_inheritance='_base_' in cfg))
                    archive.use(path,category='metadata_historical_config')
                except (ValueError,SyntaxError) as exc:
                    configs.append(dict(path=str(path),error=str(exc)))
            points=consolidate_history(training_history(directory))
            for p in points:
                for src in p['sources'].split(';'): archive.use(src,category='metadata_historical_log')
            entries.append(dict(directory=str(directory),configs=configs,history=points,
                                checkpoint_records=[dict(path=str(p),bytes=p.stat().st_size)
                                                    for p in directory.glob('*.pth')],
                                conclusion='exploratory historical record; not a matched metadata causal ablation'))
    write_json(archive.output/'01_main_results'/'metadata_history_audit.json',entries)
    return entries


def architecture(archive):
    files=['mmdet/models/necks/aux_fpn.py','mmdet/models/necks/rahmoe.py',
           'mmdet/models/detectors/two_stage.py','mmdet/models/roi_heads/standard_roi_head.py',
           'mmdet/models/roi_heads/quality_aware_standard_roi_head.py',
           'configs/auxdet/auxdet_r50_fpn_1x_voc.py']
    references=[]
    for name in files:
        p=ROOT/name
        archive.use(p,category='architecture_source')
        needles={'aux_fpn.py':['class AuxFPN','p2_reduced = self.p2_down','return tuple(outs[:2])'],
                 'rahmoe.py':['class RAHMoE'], 'two_stage.py':['def predict('],
                 'standard_roi_head.py':['class StandardRoIHead'],
                 'quality_aware_standard_roi_head.py':['class QualityAwareStandardRoIHead'],
                 'auxdet_r50_fpn_1x_voc.py':["type='CascadeRPNHead'"]}[p.name]
        lines=p.read_text().splitlines()
        references.extend(dict(path=name,line=i,text=line.strip()) for i,line in enumerate(lines,1)
                          if any(n in line for n in needles))
    source='''flowchart TD
    Image[Image + original view/band/size metadata] --> Backbone[ResNet-50]
    Backbone --> M2DM[AuxFPN: M2DM metadata fusion]
    Image -. metadata .-> M2DM
    M2DM --> LEEM[LEEM]
    LEEM --> TD[FPN top-down]
    TD --> P2[P2 lateral]
    P2 --> Down[1x1: 256 to 64]
    Down --> MoE[Visual RAHMoE: shared + four dense routed experts]
    MoE --> Delta[Subtract bottleneck input]
    Delta --> Up[1x1: 64 to 256 and residual scale]
    Up --> Add[P2 residual addition]
    P2 --> Add
    Add --> FPN[FPN output conv: P2 and P3]
    TD --> FPN
    FPN --> RPN1[CascadeRPNHead stage 1]
    RPN1 --> RPN2[CascadeRPNHead stage 2]
    RPN2 --> RoI[RoIAlign + StandardRoIHead]
    FPN --> RoI
    RoI --> Cls[Classification + bbox regression]
    RoI --> Q[Optional Quality Head]
    Cls --> Fuse[Score fusion before bbox NMS]
    Q --> Fuse
    Fuse --> Output[Final detections]
'''
    (archive.output/'08_architecture'/'architecture.mmd').write_text(source)
    write_json(archive.output/'08_architecture'/'source_references.json',references)
    (archive.output/'08_architecture'/'README.md').write_text(
        'The diagram describes the final D model. A/C omit the P2 branch; A/B omit Quality.\n\n'
        'CascadeRPNHead has two proposal stages. RoI Head is StandardRoIHead or its '
        'QualityAwareStandardRoIHead subclass, not CascadeRoIHead. P2 augmentation occurs after '
        'top-down and before FPN output convolution. P3 bypasses the P2 branch. Original M2DM '
        'uses view/band/size metadata; the final RAHMoE Router uses visual responses.\n')


def reports(archive,summaries,overall,ablation,metadata,groups,selected,metrics):
    metric={r['model']:r for r in overall}
    claims=[f'{MODELS[m]}: AP50={100*float(metric[m]["ap50"]):.6f}%, '
            f'Recall={100*float(metric[m]["recall"]):.4f}%.' for m in MODELS]
    quality_delta=100*(float(metric['C']['ap50'])-float(metric['A']['ap50']))
    moe_delta=100*(float(metric['B']['ap50'])-float(metric['A']['ap50']))
    claims += [f'Quality minus Baseline: {quality_delta:+.4f} pp; P2 RAHMoE minus Baseline: {moe_delta:+.4f} pp. '
               'These are checkpoint comparisons; identical training controls and causal attribution are not assumed.']
    route={r['experiment']:number(r.get('AP50_unrounded')) for r in ablation}
    def matched(first,second):
        if first not in selected or second not in selected: return False
        a,b=selected[first][1],selected[second][1]
        return all(a.get(k) is not None and a.get(k)==b.get(k)
                   for k in ('checkpoint_sha256','dataset_sha256','test_cfg','evaluator','pipeline'))
    if matched('routing_dynamic','routing_uniform') and all(route.get(k) is not None for k in ('routing_dynamic','routing_uniform')):
        claims.append(f'Dynamic minus uniform route AP50: '
                      f'{100*(route["routing_dynamic"]-route["routing_uniform"]):+.6f} pp. '
                      'Small differences require same-GPU repetition before ranking.')
    if matched('branch_S1','branch_S2') and all(route.get(k) is not None for k in ('branch_S1','branch_S2')):
        claims.append(f'Shared-only S1 minus routed-only S2: '
                      f'{100*(route["branch_S1"]-route["branch_S2"]):+.6f} pp. '
                      'Interpret together with shared projection bias and source comparability.')
    domain_claims=[]
    for kind,name in (('view','Space'),('size','tiny_lt8')):
        group={r['model']:r for r in metrics if r.get('group_type')==kind
               and (r.get('group') or r.get('size_group'))==name}
        if 'A' in group and 'D' in group and all(number(group[k].get('ap50')) is not None for k in ('A','D')):
            delta=100*(float(group['D']['ap50'])-float(group['A']['ap50']))
            domain_claims.append(f'{kind}={name}: D-A AP50={delta:+.4f} pp, '
                                 f'normal GT={group["A"].get("normal_gt")}.')
    lines=['# AuxDet paper experiment archive','',
           '## 1. Dataset and experimental settings',
           'Pinned full validation: 2000 images, 4884 normal GT. Original coordinates; official VOC legacy +1 IoU. '
           'See source manifests for split hash, checkpoint identity, seed and resolved configuration. '
           'All operations in this bundle consume saved data; no model inference or training.',
           '## 2. Eight core training experiments','See T01; missing/conflicting histories remain labelled. '
           'Historical best logged epochs are separate from the four fixed evaluated checkpoints.',
           '## 3. Four-model unified performance',*claims,
           '## 4. Quality ablations','See T03 and F08–F11. Correlations describe association, not proof of mechanism. '
           'A missing 12e checkpoint association is not replaced by a 24e result.',
           '## 5. MoE ablations','See T04 and F05–F07. Dense routing computes every expert. '
           'Gate frequencies and gamma sizes alone do not establish branch utility.',
           '## 6. Domain and size results','See T05–T07 and F13–F16. SWIR historically has 8 images; '
           'the largest size group reportedly has only 3 GT; consult the actual table counts. '
           'Platform and band are correlated. Per-domain gains do not establish metadata causation.',
           *domain_claims,
           '## 7. Complexity','See T08–T09, F17–F18: Params (M) and counted Conv/Linear GMACs. '
           'Complete detector FLOPs are unavailable. No speed tests were performed; no real-time claim.',
           '## 8. Detection cases','See 07_detection_cases/case_manifest.json. Blue GT, green TP, red FP, '
           'yellow dashed FN, gray ignored GT/predictions. Fixed display threshold is not equal Recall '
           'and is not the full AP evaluation range. All panels retain identical original image mapping.',
           '## 9. Metadata historical audit',
           f'{len(metadata)} matching historical directories found; see metadata_history_audit.json. '
           'Original AuxDet M2DM uses metadata. Added P2 visual experts and Quality are separate mechanisms. '
           'No isolated causal metadata comparison is established merely by these archived records.',
           '## 10. Limitations','Single-seed evidence; some historical training controls unverified. '
           'No missing epochs or metrics fabricated. Image cases are stratified examples, not an unbiased estimate. '
           'No statistical significance or universal domain superiority claimed.',
           '## 11. Table and figure index',
           *[f'- {r["id"]}: {r["title"]}' for r in archive.table_index],
           *[f'- {r["id"]}: {r["title"]} — {r["status"]}' for r in archive.figure_index],
           '## 12. Reproducible sources','source_manifest.json records source SHA256, paths, selection '
           'decisions and exclusions. Figure plot data and table CSVs retain unrounded numeric values.',
           '## Missing or conflicting evidence',*[f'- {s}' for s in archive.issues]]
    (archive.output/'experiment_report.md').write_text('\n\n'.join(lines)+'\n')
    (archive.output/'README.md').write_text(
        '# AuxDet paper bundle\n\nRead experiment_report.md and source_manifest.json first. '
        'tables contains raw CSV, formatted Markdown and booktabs LaTeX. figures contains 300 DPI PNG '
        'and vector PDF. source_data contains plotting data and copied small source records, not checkpoints. '
        'Missing figures are listed in figure_index.csv rather than replaced by mock data. '
        'The 24-case selection uses fixed quotas; shortages are not filled with favorable cases.\n')
    for folder,ids in {'01_main_results':['T01','T02','F01','F02','F03','F04'],
        '02_ablation':['T03','T04'],'03_moe_analysis':['F05','F06','F07'],
        '04_quality_analysis':['F08','F09','F10','F11'],'05_domain_analysis':['T05','T06','T07','F12','F13','F14','F15','F16'],
        '06_complexity':['T08','T09','F17','F18']}.items():
        (archive.output/folder/'README.md').write_text(
            '# Artifact index\n\n'+'\n'.join(f'- [{i}](../'+('tables/'+i+'.md' if i.startswith('T') else
            'figures/'+i+'.png')+') — see global index for availability.' for i in ids)+'\n')
    save_csv(archive.output/'tables'/'table_index.csv',archive.table_index)
    save_csv(archive.output/'figures'/'figure_index.csv',archive.figure_index)


def build(args):
    # Fail before creating an archive if local plotting libraries are absent.
    import numpy  # noqa: F401
    import matplotlib  # noqa: F401
    from PIL import Image  # noqa: F401
    if not 0<=args.threshold<=1 or not 0<=args.num_cases<=24:
        raise ValueError('threshold must be in [0,1], num-cases in [0,24]')
    root=Path(args.experiment_root).resolve()
    if not root.is_dir(): raise FileNotFoundError(root)
    output=new_output(args.out_root or root/'07_paper_results','paper_bundle')
    for folder in FOLDERS: (output/folder).mkdir()
    archive=Archive(root,output)
    if args.sources_json:
        archive.overrides=read_json(args.sources_json)
        archive.use(args.sources_json,category='explicit_user_source_selections')
    try:
        summaries,metrics,complexity,cache=required_sources(archive,args.domain_dir,args.complexity_dir)
        found=scan(archive)
        training=histories(archive,summaries)
        selected=optional_sources(archive,found,summaries)
        overall,fusion,ablation,compact=make_tables(archive,summaries,metrics,complexity,selected)
        make_figures(archive,training,metrics,compact,selected,archive.resolve(args.domain_dir),summaries)
        groups,totals=build_cases(archive,cache,archive.resolve(args.domain_dir),summaries,args)
        metadata=metadata_audit(archive)
        architecture(archive)
        reports(archive,summaries,overall,ablation,metadata,groups,selected,metrics)
        write_json(output/'source_choices.json',{
            role:info.get('path','') for role,info in archive.selection.items()})
        git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        write_json(output/'source_manifest.json',dict(
            schema=1,git_commit=git,script_sha256=file_digest(__file__),
            official_domain_directory=str(archive.resolve(args.domain_dir)),
            official_complexity_directory=str(archive.resolve(args.complexity_dir)),
            checkpoint_sha256={k:s['checkpoint_sha256'] for k,s in summaries.items()},
            selection=archive.selection,inventory=archive.inventory,artifacts=list(archive.artifacts.values()),
            issues=archive.issues,figures=archive.figure_index,tables=archive.table_index,
            policy='Pinned official directories; unique eligible source or explicit selection; '
                   'never maximize AP or pick latest automatically; missing/conflicts stay missing.',
            data_scope='Existing logs, summaries, predictions and selected original images only. '
                       'No checkpoints loaded, copied or modified. No model inference.'))
    except Exception as exc:
        write_json(output/'FAILED.json',dict(error=repr(exc)))
        write_json(output/'source_manifest.json',dict(issues=archive.issues,inventory=archive.inventory,
                                                     artifacts=list(archive.artifacts.values()),error=repr(exc)))
        raise
    print('Paper bundle:',output)
    print('Generated figures:',sum(r['status']=='generated' for r in archive.figure_index),'/18')
    print('Unresolved issues:',len(archive.issues))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-root',type=Path,default=ROOT/'work_dirs/paper_experiments')
    p.add_argument('--domain-dir',type=Path,default=ROOT/('work_dirs/paper_experiments/07_paper_results/tables/'
                   'domain_comparison_20261206_234348_567295_f1da20a2'))
    p.add_argument('--complexity-dir',type=Path,default=ROOT/('work_dirs/paper_experiments/07_paper_results/tables/'
                   'four_model_complexity_20261207_001446_816667_7764ad52'))
    p.add_argument('--data-root',type=Path,default=ROOT/'data_root')
    p.add_argument('--out-root',type=Path)
    p.add_argument('--sources-json',type=Path,help='Explicit role:path choices for ambiguous optional sources')
    p.add_argument('--threshold',type=float,default=.5)
    p.add_argument('--num-cases',type=int,default=24)
    p.add_argument('--seed',type=int,default=42)
    return p


if __name__=='__main__':
    build(parser().parse_args())
