from flask import Flask, request, send_file
from tts_model import TTS_model,parse_args  # 假设有一个函数 text_to_pcm，负责文本到语音的转换
import os


app = Flask(__name__)

@app.route('/convert_text_to_pcm', methods=['POST'])
def convert_text_to_pcm():
    if request.method == 'POST':
        data = request.get_json()  # 假设客户端以 JSON 格式发送文本数据
        text = data.get('text')    # 获取客户端发送的文本数据
        print(text)
        # 调用文本到语音转换函数，将文本转换为 PCM 音频数据
        model.predict(text)

        # 将 PCM 数据写入文件（假设 pcm_data 是音频数据）
        file_path = 'test.wav'

        # 返回 PCM 音频文件给客户端
        return send_file(os.path.join(args.output_dir,file_path), as_attachment=True)
    else:
        return "Method Not Allowed", 405

if __name__ == '__main__':
    args = parse_args()
    model = TTS_model(args)
    app.run(host='0.0.0.0', port=4396)
