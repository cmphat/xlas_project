"""Observe a real child process; never start training on import or page refresh."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import psutil
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource
def jobs():
    return {'lock': threading.Lock(), 'process': None, 'run': None, 'monitor': None}


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def launch(job, flags=None):
    with job['lock']:
        if job['process'] is not None and job['process'].poll() is None:
            return
        run = ROOT / 'outputs/training' / (datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:6])
        run.mkdir(parents=True)
        command = [sys.executable, '-u', str(ROOT / 'scripts/train_observed.py'), '--run-dir', str(run)]
        if flags:
            command.extend(flags)
        (run / 'command.json').write_text(json.dumps(command, indent=2), encoding='utf-8')
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
        with (run / 'train.log').open('wb') as log:
            proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        job.update(process=proc, run=run, monitor=psutil.Process(proc.pid), stopped=False)


@st.fragment(run_every=2)
def monitor(job):
    proc, run = job['process'], job['run']
    if proc is None:
        st.info('Chưa khởi chạy huấn luyện trong phiên máy chủ này.')
        return
    code = proc.poll()
    state = read_json(run / 'status.json')
    st.caption(f'PID: {proc.pid} · Thư mục: {run}')
    if code is None:
        st.info(f"Tiến trình đang chạy · Bước: {state.get('stage', 'starting')}")
        try:
            p = job['monitor']
            cpu = p.cpu_times()
            a, b, c = st.columns(3)
            a.metric('CPU tiến trình (%)', f'{p.cpu_percent():.1f}')
            b.metric('RAM (MB)', f'{p.memory_info().rss / 1024**2:.1f}')
            c.metric('CPU tích lũy (giây)', f'{cpu.user + cpu.system:.1f}')
            st.caption('CPU đọc từ hệ điều hành; có thể vượt 100% khi dùng nhiều lõi. Tiến trình sống không đồng nghĩa chất lượng mô hình tốt.')
        except psutil.Error:
            pass
        if state.get('total'):
            st.progress(state['completed']/state['total'], text=f"{state['completed']}/{state['total']} của bước hiện tại")
        if st.button('Dừng tiến trình đang chạy'):
            proc.terminate()
            job['stopped'] = True
            st.warning('Đã gửi lệnh dừng; kết quả dở dang không được coi là hoàn tất.')
    elif code == 0 and state.get('stage') == 'completed' and (run / 'summary.json').exists():
        st.success('Huấn luyện và đánh giá hoàn tất, tiến trình trả exit code 0.')
    else:
        st.error(f"{'Đã dừng' if job.get('stopped') else 'Không hoàn tất'} · exit code {code}. Xem log bên dưới.")
    if state:
        st.json(state, expanded=False)
    log_path = run / 'train.log'
    if log_path.exists():
        with log_path.open('rb') as f:
            f.seek(max(0, log_path.stat().st_size - 16000))
            tail = f.read().decode('utf-8', errors='replace')
        st.code(tail, language='text')
        st.download_button('Tải toàn bộ log', log_path.read_bytes(), file_name='train.log')
    if code == 0 and state.get('stage') == 'completed':
        show_results(run, 'live')


def show_results(run, context='history'):
    summary = read_json(run / 'summary.json')
    if not summary:
        st.warning('Chưa có báo cáo hoàn tất.')
        return
    if summary.get('experiment_flags'):
        st.caption('Cấu hình thí nghiệm: ' + json.dumps(summary['experiment_flags'], ensure_ascii=False))
    st.write('Phân loại trên crop từ nhãn thật — không phải độ chính xác trên ảnh đường phố:')
    st.json(summary.get('test_crop_metrics', {}))
    st.write('Ảnh toàn cảnh: ghép dự đoán với nhãn thật cùng lớp tại IoU ≥ 0.5 & VOC AP@0.5:')
    st.json(summary.get('test_scene_metrics', {}))
    if summary.get('test_proposal_recall'):
        st.write('Proposal Recall theo kích thước biển (class-agnostic IoU ≥ 0.5):')
        st.json(summary['test_proposal_recall'])
    st.code(str(run / 'classical_svm.pkl'), language='text')
    st.caption('Dán đường dẫn checkpoint này vào thanh bên mục Nhận diện để thử mô hình vừa train.')
    st.write('20 ảnh test đầu theo danh sách cố định: xanh = nhãn thật (GT), đỏ = dự đoán (PRED).')
    examples = sorted((run / 'scene_examples').glob('*.jpg'))
    if examples:
        chosen = st.selectbox('Ảnh đối chiếu', examples, format_func=lambda p: p.name, key=f'{context}_{run}')
        st.image(str(chosen))
    with st.expander('Nguồn dữ liệu, cấu hình và mã kiểm tra checkpoint'):
        st.json(read_json(run / 'provenance.json'))
    st.download_button('Tải báo cáo JSON', json.dumps(summary, ensure_ascii=False, indent=2), 'summary.json', key=f'download_{context}_{run}')


def render_training():
    st.header('Huấn luyện phần Minh: HOG + HSV/LAB + SVM')
    st.write('Chỉ bắt đầu khi bạn bấm nút bên dưới. Mỗi lần chạy tạo thư mục riêng; không ghi đè model cũ.')
    st.warning('SVM học phân loại crop từ nhãn thật. Bật Bước D để train thêm bộ lọc Biển/Nền với Hard-Negative Mining trên tập train và chọn ngưỡng trên val.')
    st.write('Dữ liệu: VNTS tại data/archive/archive; dùng split_70_15_15 cố định. Không trộn VR-TSD (55 lớp) vào danh mục VNTS (52 lớp).')

    c1, c2, c3 = st.columns(3)
    use_ms = c1.checkbox('Bước C: Tìm vùng đa độ phân giải (bắt biển nhỏ)', value=True)
    use_gate = c2.checkbox('Bước D: Bộ lọc Biển/Nền + Hard Negatives', value=True)
    use_dodg = c3.checkbox('Bước E: Thêm đặc trưng DoDG + CLBP (SPIC 2021)', value=False)

    flags = []
    if use_ms:
        flags.append('--multi-scale')
    if use_gate:
        flags.append('--use-sign-gate')
    if use_dodg:
        flags.append('--use-dodg-clbp')

    flag_str = (' ' + ' '.join(flags)) if flags else ''
    st.caption('Không có epoch/loss theo từng vòng cho SVM này. Khi fit, xem CPU tích lũy, RAM và log; giao diện không ước lượng % hoàn thành.')
    st.code(f'"{sys.executable}" -u scripts/train_observed.py --run-dir outputs/training/<ma-lan-chay-moi>{flag_str}', language='text')
    job = jobs()
    active = job['process'] is not None and job['process'].poll() is None
    if st.button('Bắt đầu TRAIN SVM + đánh giá', type='primary', disabled=active):
        launch(job, flags=flags)
    monitor(job)
    with st.expander('Kết quả các lần chạy đã lưu trên đĩa'):
        runs = sorted((ROOT / 'outputs/training').glob('*/summary.json'), reverse=True)
        if runs:
            selected = st.selectbox('Lần chạy', [p.parent for p in runs], format_func=lambda p: p.name)
            show_results(selected)
        else:
            st.write('Chưa có lần chạy hoàn tất được lưu bằng quy trình này.')
    st.caption('Nếu tắt rồi mở lại máy chủ Streamlit, danh sách tiến trình trong bộ nhớ mất. Kiểm tra PID trong Task Manager và log trên đĩa trước khi khởi chạy thêm.')
