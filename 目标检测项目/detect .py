import os
import json
import base64
import requests
import cv2
import time
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import websockets
import asyncio
import numpy as np
from ultralytics import YOLO
from collections import defaultdict

DEFAULT_CONFIG = {
    "rtspUrl": "rtsp://192.168.1.28:8080/h264_ulaw.sdp",
    "reportUrl": "http://192.168.30.9:9997/data",
    "algorithm": [{"name": "smoke", "threshold": 0.6}],
    "area": None
}


class CameraManager:
    _instances = defaultdict(lambda: None)

    @classmethod
    def get_instance(cls, config, force_restart=False):
        camera_id = config.get("id", "default")
        if force_restart and cls._instances[camera_id]:
            cls.release_instance(camera_id)
        if cls._instances[camera_id] is None:
            print(f"创建新的摄像头处理器 ID: {camera_id}")
            cls._instances[camera_id] = VideoProcessor(config)
            cls._instances[camera_id].start_processes()
        return cls._instances[camera_id]

    @classmethod
    def get_existing_instance(cls, camera_id):
        """获取已存在的摄像头实例，如果不存在则返回None"""
        return cls._instances[camera_id]

    @classmethod
    def release_instance(cls, camera_id):
        if cls._instances[camera_id]:
            print(f"释放摄像头资源 ID: {camera_id}")
            cls._instances[camera_id].stop_processes()
            del cls._instances[camera_id]


class VideoProcessor:
    def __init__(self, config):
        self.config = config
        self.id = config.get("id", "default")
        self.device_name = config.get("deviceName", "")
        self.raw_frame_queue = mp.Queue(maxsize=30)
        self.detected_queue = mp.Queue(maxsize=30)
        self.stream_queue = mp.Queue(maxsize=30)  # 用于视频流传输的队列
        self.processes = []
        self.running = mp.Value('b', False)

        self.algorithm_config = json.dumps(config['algorithm'], ensure_ascii=False)
        self.area_config = json.dumps(config.get('area'), ensure_ascii=False) if config.get('area') else None
        self.rtsp_url = config['rtspUrl']
        self.report_url = config['reportUrl']
        self.qwen_server_url = "http://localhost:5001/analyze"

    def start_processes(self):
        if not self.running.value:
            self.running.value = True
            self.processes = [
                mp.Process(
                    target=VideoProcessor.video_capture_worker,
                    args=(self.rtsp_url, self.raw_frame_queue, self.running)
                ),
                mp.Process(
                    target=VideoProcessor.detection_worker,
                    args=(
                        self.algorithm_config,
                        self.area_config,
                        self.raw_frame_queue,
                        self.detected_queue,
                        self.running,
                        self.report_url,
                        self.id,
                        self.device_name,
                        self.qwen_server_url,
                        self.stream_queue
                    )
                ),
                mp.Process(
                    target=VideoProcessor.display_worker,
                    args=(self.detected_queue, self.running, self.id)
                )
            ]
            for p in self.processes:
                p.daemon = True
                p.start()

    def stop_processes(self):
        if self.running.value:
            self.running.value = False
            for p in self.processes:
                if p.is_alive():
                    p.terminate()

    @staticmethod
    def video_capture_worker(rtsp_url, frame_queue, running):
        print(f"视频采集进程启动: {rtsp_url}")
        if rtsp_url.isdigit():
            cap = cv2.VideoCapture(int(rtsp_url))
        else:
            cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)

        try:
            while running.value:
                success, frame = cap.read()
                if success:
                    resized_frame = cv2.resize(frame, (640, 480))
                    if not frame_queue.full():
                        frame_queue.put(resized_frame)
                    else:
                        try:
                            frame_queue.get(timeout=0.1)
                        except mp.queues.Empty:
                            pass
                else:
                    print("摄像头异常，尝试重连...")
                    cap.release()
                    cap = cv2.VideoCapture(int(rtsp_url))
                    time.sleep(1)
        finally:
            cap.release()
            print("视频采集进程退出")

    @staticmethod
    def detection_worker(
            algorithm_config,
            area_config,
            in_queue,
            out_queue,
            running,
            report_url,
            camera_id,
            device_name,
            qwen_server_url,
            stream_queue
    ):
        print("目标检测进程启动")
        algorithms = json.loads(algorithm_config)
        area = json.loads(area_config) if area_config else None

        models = {}
        for alg in algorithms:
            model_path = f"{alg['name']}.pt"
            if os.path.exists(model_path):
                models[alg['name']] = YOLO(model_path)
            else:
                print(f"模型未找到: {model_path}")

        area_x = area['x'] if area else 0
        area_y = area['y'] if area else 0
        area_w = area['width'] if area else 0
        area_h = area['height'] if area else 0

        executor = ThreadPoolExecutor(max_workers=2)
        alert_count = 0
        start_time = time.time()

        try:
            while running.value:
                if in_queue.empty():
                    time.sleep(0.01)
                    continue

                raw_frame = in_queue.get()
                annotated_frame = raw_frame.copy()
                alert_data = None

                # if area:
                #     cv2.rectangle(annotated_frame, (area_x, area_y), (area_x + area_w, area_y + area_h), (0, 255, 0), 2)

                for alg in algorithms:
                    model = models.get(alg['name'])
                    if not model:
                        continue

                    results = model.predict(
                        source=raw_frame,
                        conf=float(alg['threshold']),
                        verbose=False
                    )

                    if results[0].boxes:
                        for box in results[0].boxes:
                            if int(box.cls[0]) != 0:
                                continue

                            x1, y1, x2, y2 = map(int, box.xyxy[0])

                            if area:
                                center_x = (x1 + x2) // 2
                                center_y = (y1 + y2) // 2
                                if not (area_x <= center_x <= area_x + area_w and
                                        area_y <= center_y <= area_y + area_h):
                                    continue

                            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                            label = f"{alg['name'].upper()}: {float(box.conf[0]):.2f}"
                            (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                            label_y = y1 - 15 if y1 - 15 > 15 else y1 + 15
                            cv2.rectangle(annotated_frame, (x1, label_y - label_height - 5),
                                          (x1 + label_width, label_y + 5), (0, 0, 255), -1)
                            cv2.putText(annotated_frame, label, (x1, label_y),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                            if alert_data is None:
                                current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                                _, img_encoded = cv2.imencode('.jpg', annotated_frame,
                                                              [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                                img_base64 = base64.b64encode(img_encoded.tobytes()).decode('utf-8')

                                alert_data = {
                                    'img_base64': img_base64,
                                    'data': json.dumps({
                                        "id": camera_id,
                                        "deviceName": device_name,
                                        "timestamp": current_time,
                                        "algorithm": algorithms,
                                        "area": area,
                                        "image_info": {
                                            "format": "jpg",
                                            "size": f"{annotated_frame.shape[1]}x{annotated_frame.shape[0]}"
                                        }
                                    }, ensure_ascii=False)
                                }

                # 将帧推送到视频流队列
                try:
                    if not stream_queue.full():
                        _, buffer = cv2.imencode('.jpg', annotated_frame,
                                                 [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                        jpeg_bytes = buffer.tobytes()
                        stream_queue.put(jpeg_bytes)
                    else:
                        try:
                            stream_queue.get(timeout=0.1)
                        except mp.queues.Empty:
                            pass
                except Exception as e:
                    print(f"视频流队列错误: {str(e)}")

                elapsed_time = time.time() - start_time
                if elapsed_time >= 1:
                    alert_count = 0
                    start_time = time.time()

                if alert_data and alert_count < 5:
                    out_queue.put((annotated_frame, alert_data['img_base64'], alert_data['data']))
                    executor.submit(VideoProcessor.async_upload, report_url, alert_data['img_base64'],
                                    alert_data['data'])
                    # executor.submit(VideoProcessor.send_to_qwen, qwen_server_url, annotated_frame, report_url)
                    alert_count += 1
                else:
                    out_queue.put((annotated_frame, None, None))

        except Exception as e:
            print(f"检测异常: {str(e)}")
        finally:
            executor.shutdown()
            print("目标检测进程退出")

    @staticmethod
    def display_worker(in_queue, running, camera_id):
        print(f"显示进程启动: {camera_id}")
        cv2.namedWindow(f'AI Monitoring - {camera_id}', cv2.WINDOW_NORMAL)

        try:
            while running.value:
                if not in_queue.empty():
                    frame, _, _ = in_queue.get()
                    cv2.imshow(f'AI Monitoring - {camera_id}', frame)
                cv2.waitKey(1)
        finally:
            cv2.destroyAllWindows()
            print("显示进程退出")

    @staticmethod
    def async_upload(report_url, img_base64, json_data):
        try:
            payload = json.loads(json_data)
            payload.update({
                "image_base64": img_base64,
                "image_info": {
                    "encoding": "base64",
             ** payload["image_info"]
            }
            })

            retries = 0
            while retries < 3:
                try:
                    res = requests.post(
                        report_url,
                        json=payload,
                        headers={'Content-Type': 'application/json; charset=utf-8'},
                        timeout=5
                    )
                    if res.status_code == 200:
                        print("报警上报成功")
                        break
                    else:
                        print(f"上报失败，状态码：{res.status_code}")
                        retries += 1
                        time.sleep(1)
                except requests.exceptions.RequestException as e:
                    print(f"网络错误：{str(e)}")
                    retries += 1
                    time.sleep(2)

            if retries == 3:
                print("报警上报失败，已达最大重试次数")

        except Exception as e:
            print(f"上报数据处理失败: {str(e)}")

    @staticmethod
    def send_to_qwen(qwen_server_url, frame, report_url):
        try:
            _, img_encoded = cv2.imencode('.jpg', frame)
            files = {'image': ('image.jpg', img_encoded.tobytes())}
            data = {'reportUrl': report_url}
            res = requests.post(qwen_server_url, files=files, data=data)
            if res.status_code == 200:
                print("图片已发送到Qwen服务器，结果：", res.json())
            else:
                print(f"发送到Qwen服务器失败，状态码：{res.status_code}")
        except Exception as e:
            print(f"发送到Qwen服务器时出错：{str(e)}")


async def stream_video_frames(websocket, camera_id):
    """持续从视频流队列中获取帧并发送给客户端"""
    try:
        processor = CameraManager.get_existing_instance(camera_id)
        if not processor:
            print(f"未找到摄像头处理器: {camera_id}")
            await websocket.send(json.dumps({
                "status": "error",
                "message": "摄像头未启动，请先发送配置"
            }, ensure_ascii=False))
            return

        last_ping = time.time()
        while True:
            # 保持连接活力
            if time.time() - last_ping > 30:  # 每30秒发送一次ping
                try:
                    await websocket.ping()
                    last_ping = time.time()
                except:
                    break

            try:
                # 从视频流队列中获取帧
                frame_data = processor.stream_queue.get(timeout=5.0)
                # 发送二进制帧数据
                await websocket.send(frame_data)
            except mp.queues.Empty:
                # 队列为空，继续等待
                await asyncio.sleep(0.1)
            except Exception as e:
                print(f"视频流错误: {str(e)}")
                break
    except Exception as e:
        print(f"视频流任务终止: {str(e)}")
    finally:
        print(f"摄像头 {camera_id} 的流传输结束")


async def websocket_handler(websocket):
    stream_tasks = {}
    try:
        async for message in websocket:
            try:
                data = json.loads(message)
                print(f"接收消息: {json.dumps(data, indent=2, ensure_ascii=False)}")
            except json.JSONDecodeError:
                print("无效的 JSON 数据")
                continue

            camera_id = data.get('id')
            action = data.get('action')

            # 关闭摄像头请求
            if action == 'close':
                if camera_id:
                    CameraManager.release_instance(camera_id)
                    # 关闭对应的流任务
                    if camera_id in stream_tasks:
                        stream_tasks[camera_id].cancel()
                        del stream_tasks[camera_id]
                # 发送中文确认消息
                await websocket.send(json.dumps(
                    {"status": "success", "message": "关闭摄像头请求已接收"},
                    ensure_ascii=False
                ))
                continue

            # 启动视频流请求
            if action == 'start_stream':
                # 如果之前已经有该摄像头的流任务，先取消
                if camera_id in stream_tasks:
                    stream_tasks[camera_id].cancel()

                # 启动新的流任务
                stream_tasks[camera_id] = asyncio.create_task(stream_video_frames(websocket, camera_id))
                # 发送中文确认消息
                await websocket.send(json.dumps(
                    {"status": "success", "message": "视频流已启动"},
                    ensure_ascii=False
                ))
                continue

            # 默认操作 - 创建或更新摄像头配置
            config = {**DEFAULT_CONFIG, ** data}
            CameraManager.get_instance(config, force_restart=True)
            # 发送中文确认消息
            await websocket.send(json.dumps(
                {"status": "success", "message": "配置已接收"},
                ensure_ascii=False
            ))

    except websockets.exceptions.ConnectionClosed:
        print("WebSocket 连接已关闭")
    finally:
        # 清理所有流任务
        for task in stream_tasks.values():
            task.cancel()
        await asyncio.gather(*stream_tasks.values(), return_exceptions=True)
        await websocket.close()


async def main():
    async with websockets.serve(websocket_handler, "0.0.0.0", 5000):
        print("服务器运行中：ws://0.0.0.0:5000")
        await asyncio.Future()


if __name__ == '__main__':
    mp.set_start_method('spawn')
    asyncio.run(main())