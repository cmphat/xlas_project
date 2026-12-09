"""Training control and evaluation checks; no dataset training is started here."""
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from scripts import train_observed as worker


def test_scene_wrong_class_duplicate_and_missed_boxes():
    truth = [{'class_id': 1, 'bbox': [0, 0, 10, 10]}, {'class_id': 2, 'bbox': [20, 20, 30, 30]}]
    predictions = [
        {'class_id': 1, 'bbox': [0, 0, 10, 10], 'confidence': .9},
        {'class_id': 1, 'bbox': [0, 0, 10, 10], 'confidence': .8},
        {'class_id': 1, 'bbox': [20, 20, 30, 30], 'confidence': .7},
    ]
    assert worker.match_scene(predictions, truth) == (1, 2, 1)
    assert worker.match_scene([], truth) == (0, 0, 2)
    assert worker.match_scene(predictions, []) == (0, 3, 0)


def test_preflight_rejects_identical_images_across_splits(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, 'ROOT', tmp_path)
    dataset = tmp_path / 'data/archive/archive'
    (dataset / 'images').mkdir(parents=True)
    (dataset / 'labels').mkdir()
    (dataset / 'classes.txt').write_text('P.102\n')
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/config.yaml').write_text('class_codes: [P.102]\nclass_names: [Stop]\n')
    splits = tmp_path / 'outputs/metrics/split_70_15_15'
    splits.mkdir(parents=True)
    for split in ('train', 'val', 'test'):
        (splits / f'{split}_files.txt').write_text(f'{split}.jpg\n')
        (dataset / 'images' / f'{split}.jpg').write_bytes(b'identical image content')
        (dataset / 'labels' / f'{split}.txt').write_text('0 .5 .5 .2 .2\n')
    with pytest.raises(ValueError, match='crosses splits'):
        worker.preflight()


def test_app_idle_does_not_launch_training(monkeypatch):
    from app import training_panel
    def forbidden(*args, **kwargs):
        raise AssertionError('Training launched without button click')
    monkeypatch.setattr(training_panel, 'launch', forbidden)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app/streamlit_app.py').run(timeout=30)
    assert not app.exception
    assert any('Bắt đầu TRAIN' in b.label for b in app.button)
    app.run(timeout=30)
    assert not app.exception


def test_scene_sample_renders_heatmaps_without_matplotlib_error():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app/streamlit_app.py').run(timeout=30)
    app.sidebar.radio[0].set_value('Nhận diện').run(timeout=30)
    sample = next(s for s in app.selectbox if 'Tập Test' in s.label)
    sample.select_index(1).run(timeout=30)
    assert not app.exception
    assert any('chưa có báo cáo' in w.value for w in app.warning)


def test_launch_requires_explicit_call_and_blocks_duplicate(tmp_path, monkeypatch):
    from app import training_panel as panel
    import threading
    commands = []
    class FakeProcess:
        pid = 123
        def poll(self):
            return None
    def fake_popen(command, **kwargs):
        commands.append((command, kwargs))
        return FakeProcess()
    monkeypatch.setattr(panel, 'ROOT', tmp_path)
    monkeypatch.setattr(panel.subprocess, 'Popen', fake_popen)
    monkeypatch.setattr(panel.psutil, 'Process', lambda pid: object())
    job = {'lock': threading.Lock(), 'process': None}
    panel.launch(job)
    panel.launch(job)
    assert len(commands) == 1
    command, options = commands[0]
    assert '-u' in command and '--run-dir' in command
    assert options['cwd'] == tmp_path
    assert json.loads((job['run'] / 'command.json').read_text()) == command
