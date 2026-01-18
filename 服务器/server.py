import argparse
import torch

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria

from PIL import Image
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import requests
from PIL import Image
from io import BytesIO
from transformers import TextStreamer
from flask import Flask
from flask import request
import os

global count
count = 0
# ----------Load Model------------
# Model
model_path = '/data/llava'
disable_torch_init()
model_name = get_model_name_from_path(model_path)
tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, None, model_name, False, False) # args.model_path, args.model_base, model_name, args.load_8bit, args.load_4bit

if 'llama-2' in model_name.lower():
    conv_mode = "llava_llama_2"
elif "v1" in model_name.lower():
    conv_mode = "llava_v1"
elif "mpt" in model_name.lower():
    conv_mode = "mpt"
else:
    conv_mode = "llava_v0"


app=Flask(__name__)
 
# 定义路由
@app.route("/photo", methods=['POST'])
def get_frame():
    # 接收图片
    upload_file = request.files['file']
    inp_prompt = request.files['prompt'].readline().decode('utf-8')
    # 获取图片名
    file_name = upload_file.filename
    # 文件保存目录（桌面）
    file_path=r'/home/jxq/LLaVA-main/llava/server/extract_result/'
    if upload_file:
        # 地址拼接
        file_paths = os.path.join(file_path, file_name)
        # 保存接收的图片到桌面
        upload_file.save(file_paths)


        # -------------LLM-----------------
        print('Begin describe picture!')
        def load_image(image_file):
            if image_file.startswith('http') or image_file.startswith('https'):
                response = requests.get(image_file)
                image = Image.open(BytesIO(response.content)).convert('RGB')
            else:
                image = Image.open(image_file).convert('RGB')
            return image
        

        pic_list = os.listdir('/home/jxq/LLaVA-main/llava/server/extract_result/')
        if len(pic_list) == 0:
            print('No picture!')
        else:
            # Read picture
            for pic in pic_list:
                image = load_image('/home/jxq/LLaVA-main/llava/server/extract_result/'+pic)
                image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'].half().cuda()
                # inp = "Please describe this image in Chinese and give a brief summary"
                inp = "用20个字以内的中文回答这个问题：" + inp_prompt
                conv = conv_templates[conv_mode].copy()
                if "mpt" in model_name.lower():
                    roles = ('user', 'assistant')
                else:
                    roles = conv.roles
                if model.config.mm_use_im_start_end:
                    inp = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + inp
                else:
                    inp = DEFAULT_IMAGE_TOKEN + '\n' + inp
                conv.append_message(conv.roles[0], inp)
            #     global count
            #     if count == 0:
            # # first message
            #         if model.config.mm_use_im_start_end:
            #             inp = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + inp
            #         else:
            #             inp = DEFAULT_IMAGE_TOKEN + '\n' + inp
            #         conv.append_message(conv.roles[0], inp)
            #         count = count + 1
            #     else:
            #         # later messages
            #         conv.append_message(conv.roles[0], inp)
                conv.append_message(conv.roles[1], None)
                prompt = conv.get_prompt()

                input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
                stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
                keywords = [stop_str]
                stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)
                streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

                # print('111', input_ids.shape)

                with torch.inference_mode():
                    output_ids = model.generate(
                        input_ids,
                        images=image_tensor,
                        do_sample=True,
                        temperature=0.2,
                        max_new_tokens=1024,
                        streamer=streamer,
                        use_cache=True,
                        stopping_criteria=[stopping_criteria])

                outputs = tokenizer.decode(output_ids[0, input_ids.shape[1]:]).strip()
                conv.messages[-1][-1] = outputs

            for file in os.listdir('/home/jxq//LLaVA-main/llava/server/extract_result/'):
                os.remove('/home/jxq//LLaVA-main/llava/server/extract_result/'+file)
    return outputs
 
if __name__ == "__main__":
    app.json.ensure_ascii = False
    app.config['JSON_AS_ASCII'] = False
    app.run(host='0.0.0.0',port=5120)
