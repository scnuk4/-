import requests
import cv2
import time
import os
import wave
import pyaudio
import threading
import pvporcupine
import pyaudio
import struct
host_ip = '172.16.20.13'
class CameraDisplay:
    def __init__(self):
        self.capture_image = False
        self.stop_camera = False  # 新增标志，用于通知摄像头线程停止
        self.cap = cv2.VideoCapture(0)
    def show_camera(self):
        while not self.stop_camera:
            ret, frame = self.cap.read()
            cv2.imshow('Camera Feed', frame)
            if self.capture_image:
                cv2.imwrite('pic.jpg', frame)
                print("已获取当前图像！")
                self.capture_image = False
            # 如果按下ESC键则退出循环
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
        self.release_camera()
    def release_camera(self):
        self.cap.release()
        cv2.destroyAllWindows()
camera_display = CameraDisplay()
# 创建一个线程来实时显示摄像头内容
camera_thread = threading.Thread(target=camera_display.show_camera)
camera_thread.start()
def recognize_speech(file_path):
    # 设置服务器端API的URL
    api_url = 'http://'+host_ip+':4397/recognize'  # 请替换成你的服务器地址
    try:
        # 读取 PCM 音频文件的二进制数据
        with open(file_path, 'rb') as audio_file:
            # 构建 POST 请求的数据
            files = {'audio': audio_file}
            # 发送 POST 请求到服务器
            response = requests.post(api_url, files=files)
            if response.status_code == 200:
                result = response.json()
                recognized_text = result.get('text')
                if recognized_text == []:
                    print("文件未找到11")
                    return None
                else:
                    return recognized_text[0]['value']
            else:
                print("请求失败:", response.status_code)
                return None
    except FileNotFoundError:
        print("文件未找到")
        return None
    except requests.exceptions.RequestException as e:
        print("请求异常:", e)
        return None

def play_wav_file(file_path):
    CHUNK = 1024
    wf = wave.open(file_path, 'rb')
    p = pyaudio.PyAudio()
    stream = p.open(
        format=p.get_format_from_width(wf.getsampwidth()),
        channels=wf.getnchannels(),#声道数
        rate=wf.getframerate(),#采样率
        output=True
    )
    data = wf.readframes(CHUNK)#读取n个帧的音频数据
    while data:
        stream.write(data)
        data = wf.readframes(CHUNK)
    stream.stop_stream()
    stream.close()
    p.terminate()
    wf.close()

def TTS_custom(text='你好，这是一个测试文本。'):
    text_data = {
        'text': text
    }

    # 向服务器端发送 POST 请求
    response = requests.post('http://'+host_ip+':4396/convert_text_to_pcm', json=text_data)
    if response.status_code == 200:
        # 将返回的音频文件保存到本地
        with open('output_audio.wav', 'wb') as output_file:
            output_file.write(response.content)
        print("wav 音频文件已保存。")
    else:
        print("请求失败。")

def record_audio(duration, filename):
    chunk = 1024
    sample_format = pyaudio.paInt16
    channels = 1
    fs = 16000
    p = pyaudio.PyAudio()
    stream = p.open(format=sample_format,
                    channels=channels,
                    rate=fs,
                    frames_per_buffer=chunk,
                    input=True)
    frames = []
    print("开始录音...")
    for i in range(int(fs / chunk * duration)):
        data = stream.read(chunk)
        frames.append(data)
    print("录音结束.")
    stream.stop_stream()
    stream.close()
    p.terminate()
    wf = wave.open(filename, 'wb')
    wf.setnchannels(channels)
    wf.setsampwidth(pyaudio.PyAudio().get_sample_size(sample_format))
    wf.setframerate(fs)
    wf.writeframes(b''.join(frames))
    wf.close()
def start_llava():
    duration = 3  # 录音时长，单位秒
    pcm_audio_path = './record.wav'  # 保存的文件名
    record_audio(duration, pcm_audio_path)
    ss = recognize_speech(pcm_audio_path)
    if ss == None or len(ss) <= 3:
        print('done1')
        time.sleep(0.2)
    else:
        print(ss)
        camera_display.capture_image = True
        describe = ''
        print('传输图片')
        # API地址
        url = 'http://' + host_ip + ':5120/photo'
        # 图片地址
        file_path = './pic.jpg'
        # 图片名
        file_name = file_path.split('/')[-1]
        # 二进制打开图片
        file = open(file_path, 'rb')
        # 拼接参数
        # f = open('prompt.txt', 'w')
        # f.writelines(ss)
        # f.close()
        with open('prompt.txt', 'w', encoding='utf-8') as ft:
            # 写入内容到文件
            ft.writelines(ss)
        ft.close()
        f = open('prompt.txt', 'rb')
        files = {'file': (file_name, file, 'image/jpg'), 'prompt': (f)}
        # 发送post请求到服务器端
        r = requests.post(url, files=files)
        # 获取服务器返回的图片，字节流返回
        result = r.content
        describe = str(result, 'utf-8')[:-4]
        print(describe)
        TTS_custom(describe)
        play_wav_file('./output_audio.wav')
        print('done')
        time.sleep(0.2)
        os.remove('./record.wav')




if __name__ == "__main__":
    # 主程序逻辑
    while True:
            start_llava()
    porcupine.delete()
    camera_thread.join()