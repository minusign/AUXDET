"""CPU artifact builder tests; no server data or checkpoints required."""
import ast
from collections import Counter
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.analysis_tools.build_auxdet_paper_bundle import (
    Archive, FOLDERS, candidate_groups, complete_summary, config_identity,
    consolidate_history, official_matching, read_config, select_cases,
    training_history, required_sources, save_csv)
from tools.analysis_tools.analyze_rahmoe_routing import file_digest


class TestSourceRules(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.output=self.root/'bundle'; self.output.mkdir()
        for name in FOLDERS: (self.output/name).mkdir()
        self.archive=Archive(self.root,self.output)

    def test_ambiguous_sources_never_choose_best_or_latest(self):
        old=self.root/'old.json'; new=self.root/'new.json'
        old.write_text('{"ap":0.9}'); new.write_text('{"ap":0.5}')
        self.assertIsNone(self.archive.choose('routing_dynamic',[old,new]))
        self.archive.overrides['routing_dynamic']=str(new)
        self.assertEqual(self.archive.choose('routing_dynamic',[old,new]),new.resolve())
        self.assertEqual(self.archive.selection['routing_dynamic']['rule'],'explicit override')

    def test_no_completed_field_required_and_failed_smoke_excluded(self):
        folder=self.root/'run'; folder.mkdir()
        path=folder/'routing_summary.json'
        for filename in ('routing_ablation.csv','expert_usage.csv','target_background_gates.csv'):
            (folder/filename).write_text('header\n')
        summary=dict(checkpoint_sha256='abc',images=2000,gt_count=4884)
        self.assertIsNone(complete_summary('routing',summary,path,self.root))
        self.assertIn('smoke',complete_summary('routing',dict(summary,smoke_only=True),path,self.root))
        (folder/'FAILED.json').write_text('{}')
        self.assertIn('FAILED',complete_summary('routing',summary,path,self.root))

    def test_config_read_is_literal_and_does_not_execute_code(self):
        config=self.root/'config.py'
        marker=self.root/'must_not_exist'
        config.write_text(f'open({str(marker)!r}, "w").write("bad")\n'
                          'model=dict(backbone=dict(type="ResNet"),neck=dict(type="AuxFPN"),'
                          'roi_head=dict(type="StandardRoIHead"))\ntrain_cfg=dict(max_epochs=12)\n')
        cfg=read_config(config)
        self.assertFalse(marker.exists())
        self.assertEqual(config_identity(cfg),('A',12))
        self.assertEqual(config_identity(dict(cfg,_base_=['base.py'])),(None,None))
        self.assertEqual(config_identity(dict(cfg,load_from='official_best.pth')),(None,None))
        cfg['model']['neck']['rahmoe_cfg']={'metadata_conditioned_router':True}
        self.assertEqual(config_identity(cfg),(None,None))

    def test_logs_do_not_treat_step_as_epoch_or_fill_missing(self):
        folder=self.root/'run'; folder.mkdir()
        (folder/'scalars.json').write_text('\n'.join(json.dumps(r) for r in [
            dict(step=1,**{'pascal_voc/mAP':.6}),
            dict(epoch=2,**{'pascal_voc/mAP':.7}),
            dict(epoch=4,loss=2.),dict(epoch=4,loss=4.)]))
        (folder/'run.log').write_text('Epoch(val) [2][3/3] pascal_voc/mAP: 0.70\n')
        points=consolidate_history(training_history(folder))
        self.assertEqual([p['epoch'] for p in points],[2,4])
        self.assertEqual(points[0]['ap50'],.7)
        self.assertEqual(points[1]['loss'],3.)
        self.assertNotIn('ap50',points[1])

    def test_conflicting_same_epoch_not_resolved_by_max(self):
        result=consolidate_history([
            dict(epoch=1,source='a',precision='logged',ap50=.6),
            dict(epoch=1,source='b',precision='logged',ap50=.7)])
        self.assertIsNone(result[0]['ap50'])
        self.assertIn('ap50_conflict',result[0])

    def test_tables_keep_raw_numbers_and_format_gmacs_correctly(self):
        self.archive.table('T08','Complexity',[dict(model='A',ap50=.78490722,
                              params_m=45.279044,conv_linear_gmacs=229.73384384)])
        csv=(self.output/'tables/T08.csv').read_text()
        md=(self.output/'tables/T08.md').read_text()
        tex=(self.output/'tables/T08.tex').read_text()
        self.assertIn('0.78490722',csv)
        self.assertIn('78.49%',md)
        self.assertIn('229.733844',md)
        self.assertIn('\\toprule',tex)
        self.assertIn('78.49\\%',tex)
        self.assertNotIn('GFLOPs',md)

    def test_preserves_original_and_does_not_copy_checkpoint(self):
        source=self.root/'epoch_24.pth'; source.write_bytes(b'synthetic placeholder')
        before=source.read_bytes()
        self.archive.use(source,checkpoint='abc')
        self.assertEqual(source.read_bytes(),before)
        self.assertEqual(list((self.output/'source_data').iterdir()),[])

    def test_static_no_model_or_checkpoint_execution(self):
        file=Path(__file__).resolve().parents[2]/'tools/analysis_tools/build_auxdet_paper_bundle.py'
        tree=ast.parse(file.read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
        prohibited={'load_checkpoint','train','predict','backward','save_checkpoint','inference_detector'}
        self.assertFalse(any(isinstance(n.func,ast.Attribute) and n.func.attr in prohibited for n in calls))
        self.assertFalse(any(isinstance(n.func,ast.Name) and n.func.id in prohibited for n in calls))
        self.assertNotIn('import torch',file.read_text())

    def test_pinned_sources_validate_hashes_and_real_size_schema(self):
        domain=self.root/'domain';domain.mkdir()
        complexity=self.root/'complexity';complexity.mkdir()
        hashes={m:'sha'+m for m in 'ABCD'}
        inputs={}
        for m in 'ABCD':
            path=self.root/('source'+m);path.mkdir()
            inputs[m]=str(path)
            (path/'overall_metrics.csv').write_text('header\n')
            (path/'domain_summary.json').write_text(json.dumps(dict(
                checkpoint_sha256=hashes[m],full_split_images=2000,full_split_normal_gt=4884,
                dataset_sha256='same',overall={'ap50':.78})))
        cache=domain/'paired_predictions.jsonl.gz';cache.write_bytes(b'synthetic hash fixture')
        (domain/'comparison_manifest.json').write_text(json.dumps(dict(
            checkpoint_sha256=hashes,inputs=inputs,paired_predictions_sha256=file_digest(cache))))
        (complexity/'complexity_sources.json').write_text(json.dumps({'checkpoint_sha256':hashes}))
        metrics=[dict(model=m,group_type='overall',group='all',size_group='',ap50=.78) for m in 'ABCD']
        metrics.append(dict(model='A',group_type='',group='',size_group='tiny_lt8',ap50=.8))
        save_csv(domain/'four_model_metrics.csv',metrics)
        save_csv(complexity/'four_model_complexity.csv',[dict(model=m,ap50=.78,full_model_flops='') for m in 'ABCD'])
        _,rows,_,_=required_sources(self.archive,domain,complexity)
        self.assertEqual(rows[-1]['group_type'],'size')
        cache.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            required_sources(self.archive,domain,complexity)


class TestCases(unittest.TestCase):
    def stat(self,tp=1,fp=0,fn=0):
        return dict(tp=tp,fp=fp,fn=fn,matched={0} if tp else set())

    def test_mixed_degradation_not_hidden(self):
        stats={m:self.stat() for m in 'ABCD'}
        stats['D']=self.stat(tp=2,fp=1)
        groups=candidate_groups(dict(ann={'bboxes':[[0,0,2,2]]},view='Air'),stats)
        self.assertIn('degraded_or_tradeoff',groups)
        self.assertIn('tiny_targets',groups)
        self.assertNotIn('fewer_false_positives',groups)

    def test_equal_counts_different_target_matches_not_similar(self):
        stats={m:self.stat() for m in 'ABCD'}
        stats['D']['matched']={1}
        self.assertNotIn('similar_counts_and_matches',candidate_groups(
            dict(ann={'bboxes':[[0,0,2,2]]}),stats))

    def test_reproducible_unique_balanced_selection_and_shortage(self):
        names=['fewer_misses','fewer_false_positives','degraded_or_tradeoff',
               'similar_counts_and_matches','tiny_targets','platform_Air','platform_Land','platform_Space']
        candidates=[dict(image_id=f'{g}-{i}',groups=[g]) for g in names for i in range(6)]
        first,counts=select_cases(candidates)
        second,_=select_cases(list(reversed(candidates)))
        self.assertEqual(first,second)
        self.assertEqual(len(first),24)
        self.assertEqual(len({r['image_id'] for r in first}),24)
        self.assertEqual(next(r['selected'] for r in counts if r['group']=='degraded_or_tradeoff'),4)
        selected,counts=select_cases([dict(image_id='one',groups=['fewer_misses'])])
        self.assertEqual(len(selected),1)
        self.assertEqual(next(r['selected'] for r in counts if r['group']=='degraded_or_tradeoff'),0)


HAVE_NUMPY=importlib.util.find_spec('numpy') is not None
HAVE_PIL=HAVE_NUMPY and importlib.util.find_spec('PIL') is not None
HAVE_PLOTS=HAVE_PIL and importlib.util.find_spec('matplotlib') is not None


@unittest.skipUnless(HAVE_NUMPY,'requires existing NumPy; no dependency installation')
class TestOfficialMatch(unittest.TestCase):
    def test_cached_tp_duplicate_ignore_and_threshold(self):
        match=official_matching()
        ann=dict(bboxes=[[0,0,3,3]],labels=[0],bboxes_ignore=[[20,20,23,23]],labels_ignore=[0])
        dets=[[0,0,3,3,.9],[0,0,3,3,.8],[20,20,23,23,.7],[40,40,43,43,.3]]
        s=match(ann,dets,.5)
        self.assertEqual((s['tp'],s['fp'],s['fn'],s['ignored_pred']),(1,1,0,1))
        self.assertEqual(s['duplicate_fp'],1)
        self.assertEqual(match(ann,dets,.1)['background_fp'],1)

    def test_no_predictions_no_gt_and_localization(self):
        match=official_matching()
        empty=dict(bboxes=[],labels=[],bboxes_ignore=[],labels_ignore=[])
        self.assertEqual(match(empty,[[0,0,2,2,.9]],.5)['fp'],1)
        ann=dict(bboxes=[[0,0,9,9]],labels=[0],bboxes_ignore=[],labels_ignore=[])
        self.assertEqual(match(ann,[],.5)['fn'],1)
        # 60/140 legacy IoU, in [0.3,0.5).
        result=match(ann,[[4,0,13,9,.9]],.5)
        self.assertEqual((result['localization_fp'],result['fn']),(1,1))


@unittest.skipUnless(HAVE_PLOTS,'requires existing NumPy/Matplotlib/Pillow')
class TestRendering(unittest.TestCase):
    def test_figure_render(self):
        from tools.analysis_tools.build_auxdet_paper_bundle import bar_plot
        with TemporaryDirectory() as tmp:
            root=Path(tmp); output=root/'bundle';output.mkdir()
            for f in FOLDERS:(output/f).mkdir()
            archive=Archive(root,output)
            archive.figure('F00','Synthetic rendering check',[dict(model='A',tp=1)],bar_plot('model',['tp']))
            self.assertTrue((output/'figures/F00.png').exists())
            self.assertTrue((output/'figures/F00.pdf').exists())


@unittest.skipUnless(HAVE_PIL,'requires existing NumPy/Pillow')
class TestImageRendering(unittest.TestCase):
    def test_six_panel_render(self):
        from PIL import Image
        from tools.analysis_tools.build_auxdet_paper_bundle import draw_case
        with TemporaryDirectory() as tmp:
            root=Path(tmp); output=root/'bundle';output.mkdir()
            for f in FOLDERS:(output/f).mkdir()
            archive=Archive(root,output)
            image=root/'original.png';Image.new('RGB',(64,64),'gray').save(image)
            r=dict(image_id='one',img_path=str(image),width=64,height=64,view='Air',band_type='NIR',
                   ann=dict(bboxes=[[4,4,7,7]],labels=[0],bboxes_ignore=[],labels_ignore=[]),
                   predictions={m:[[4,4,7,7,.9]] for m in 'ABCD'})
            out=draw_case(archive,r,dict(selected_group='tiny_targets'),official_matching(),.5,root)
            self.assertEqual(len(out['models']),4)
            with Image.open(output/'07_detection_cases'/out['file']) as canvas:
                self.assertEqual(canvas.width,128)


if __name__=='__main__':
    unittest.main()
