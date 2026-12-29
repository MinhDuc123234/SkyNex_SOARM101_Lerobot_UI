"""Server checks for simulator-only model execution."""
import json
import unittest
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch
import studio_server as app

class InferenceServerTests(unittest.TestCase):
    def test_stop_requests_return_and_second_stop_aborts(self):
        pipe=StringIO();process=SimpleNamespace(stdin=pipe)
        with patch.object(app,'inference_process',process),patch.object(app,'inference_session',{'id':'a','state':'running'}):
            app.inference_command('a','stop')
            self.assertEqual(app.inference_session['state'],'stopping')
            app.inference_session['state']='returning'
            app.inference_command('a','stop')
        self.assertEqual([json.loads(line)['command'] for line in pipe.getvalue().splitlines()],['stop','abort'])
    def test_rejects_real_robot_before_launch(self):
        with patch.object(app.subprocess,'Popen') as launch:
            with self.assertRaisesRegex(ValueError,'chỉ hỗ trợ chạy model trong mô phỏng'):
                app.inference_start('model','checkpoint',30,'',target='real')
            launch.assert_not_called()
    def test_rejects_concurrent_inference(self):
        with patch.object(app,'inference_process',object()):
            with self.assertRaisesRegex(ValueError,'đang chạy'):
                app.inference_start('model','checkpoint',30,'',target='sim')
    def test_rerun_repeats_the_finished_run_with_a_scene_reset(self):
        last={'model_id':'m','checkpoint':'c','duration':30,'prompt':'','fps':30,'settings':None,'target':'sim','sim':{'layout':'a','reset':False}}
        with patch.object(app,'inference_process',None),patch.object(app,'inference_last_run',last),patch.object(app,'inference_start') as start:
            with patch.object(app,'inference_session',{'id':'s','state':'running'}),self.assertRaises(ValueError):
                app.inference_rerun('s')
            with patch.object(app,'inference_session',{'id':'s','state':'stopped'}):
                app.inference_rerun('s')
        start.assert_called_once_with(**{**last,'sim':{'layout':'a','reset':True}})
    def test_rejects_invalid_fps(self):
        for fps in (0,61,30.5,True):
            with self.assertRaisesRegex(ValueError,'FPS'):
                app.inference_start('model','checkpoint',30,'',fps)
    def test_pause_and_resume_commands(self):
        pipe=StringIO();process=SimpleNamespace(stdin=pipe)
        with patch.object(app,'inference_process',process),patch.object(app,'inference_session',{'id':'a','state':'running'}):
            app.inference_command('a','pause')
            self.assertEqual(app.inference_session['state'],'pausing')
            app.inference_session['state']='paused'
            app.inference_command('a','resume')
            self.assertEqual(app.inference_session['state'],'resuming')
        self.assertEqual([json.loads(line)['command'] for line in pipe.getvalue().splitlines()],['pause','resume'])

if __name__=='__main__': unittest.main()
