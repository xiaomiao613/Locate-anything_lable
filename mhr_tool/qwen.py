import argparse
import os
import re
import xml.etree.ElementTree as ET
from collections import defaultdict

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_qwen_model(model_path):
    print(f"正在从本地路径加载模型: {model_path} ...")
    processor = AutoProcessor.from_pretrained(model_path)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        dtype="auto",
        device_map="auto",
    )
    model.eval()
    print("模型加载完成！")
    return model, processor


def parse_bool_from_text(output_text):
    text = output_text.strip()
    text_l = text.lower()
    if text_l in ("true", "false"):
        return text_l == "true"

    true_pos = text_l.find("true")
    false_pos = text_l.find("false")
    if true_pos >= 0 and (false_pos < 0 or true_pos < false_pos):
        return True
    if false_pos >= 0:
        return False
    return None


def call_qwen_obstruction(pil_image, class_name, model, processor):
    prompt = (
        "You are checking whether the target object in this cropped image is significantly occluded. "
        f"The target class is '{class_name}'. "
        "Use a conservative judgment: return true only when another foreground object clearly hides "
        "an important or large part of the target, such as the head/torso/major body area of a person "
        "or rider, or a substantial part of the vehicle or object. "
        "Do not mark true for tiny overlaps, slight edge contact, small partial blocking, natural self-overlap, "
        "motion blur, low image quality, or the crop boundary cutting off a small edge. "
        "For riders/cyclists, a passenger sitting behind the rider on the same bicycle, motorcycle, or scooter "
        "does NOT count as occlusion of the rider; treat this as a normal riding/passenger configuration unless "
        "an unrelated foreground object clearly blocks the target. "
        "You must output ONLY one word: true or false."
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    try:
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
            )
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return parse_bool_from_text(output_text), output_text
    except Exception as exc:
        print(f"本地模型推理出错: {exc}")
        return None, ""


def clamp_bbox(bbox, width, height, expand_pixels):
    xmin, ymin, xmax, ymax = bbox
    xmin = max(0, int(round(xmin)) - expand_pixels)
    ymin = max(0, int(round(ymin)) - expand_pixels)
    xmax = min(width, int(round(xmax)) + expand_pixels)
    ymax = min(height, int(round(ymax)) + expand_pixels)
    return xmin, ymin, xmax, ymax


def get_object_bbox(obj):
    bbox = obj.find("bndbox")
    if bbox is None:
        return None
    try:
        return (
            float(bbox.findtext("xmin")),
            float(bbox.findtext("ymin")),
            float(bbox.findtext("xmax")),
            float(bbox.findtext("ymax")),
        )
    except (TypeError, ValueError):
        return None


def build_pairs(input_image, input_xml):
    if os.path.isfile(input_image) and os.path.isfile(input_xml):
        return [(input_image, input_xml)]

    if not os.path.isdir(input_image):
        raise FileNotFoundError(f"--input_image 不是有效文件或目录: {input_image}")
    if not os.path.isdir(input_xml):
        raise FileNotFoundError(f"--input_xml 不是有效文件或目录: {input_xml}")

    pairs = []
    for name in sorted(os.listdir(input_image)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in IMAGE_EXTS:
            continue
        image_path = os.path.join(input_image, name)
        xml_path = os.path.join(input_xml, stem + ".xml")
        if os.path.exists(xml_path):
            pairs.append((image_path, xml_path))
        else:
            print(f"跳过，找不到对应 XML: {image_path}")
    return pairs


def normalize_classes(classes):
    normalized = set()
    for cls in classes:
        for item in cls.split(","):
            item = item.strip().lower()
            if item:
                normalized.add(item)
    return normalized


def save_occluded_crop(crop, image_path, class_key, object_index, bbox, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    xmin, ymin, xmax, ymax = bbox
    crop_name = f"{stem}_obj{object_index}_{class_key}_{xmin}_{ymin}_{xmax}_{ymax}.jpg"
    crop.save(os.path.join(output_dir, crop_name))


def process_pair(image_path, xml_path, classes, model, processor, args, records, stats):
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as exc:
        print(f"跳过，图片读取失败: {image_path}")
        print(f"读取错误: {exc}")
        return

    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        print(f"跳过，XML 解析失败: {xml_path}, {exc}")
        return

    width, height = image.size
    object_index = 0
    matched_count = 0

    for obj in root.findall("object"):
        class_name = (obj.findtext("name") or "").strip()
        class_key = class_name.lower()
        if class_key not in classes:
            object_index += 1
            continue

        bbox = get_object_bbox(obj)
        if bbox is None:
            print(f"跳过，无效 bbox: {xml_path}, object_index={object_index}")
            object_index += 1
            continue

        xmin, ymin, xmax, ymax = clamp_bbox(bbox, width, height, args.expand_pixels)
        if xmax <= xmin or ymax <= ymin:
            print(f"跳过，bbox 越界或为空: {xml_path}, object_index={object_index}, bbox={(xmin, ymin, xmax, ymax)}")
            object_index += 1
            continue

        box_area = (xmax - xmin) * (ymax - ymin)
        if box_area < args.area:
            print(
                f"跳过，bbox 面积小于阈值: {xml_path}, object_index={object_index}, "
                f"area={box_area}, min_area={args.area}"
            )
            object_index += 1
            continue

        crop = image.crop((xmin, ymin, xmax, ymax))
        if crop.size[0] == 0 or crop.size[1] == 0:
            object_index += 1
            continue

        if args.save_crops_dir:
            os.makedirs(args.save_crops_dir, exist_ok=True)
            stem = os.path.splitext(os.path.basename(image_path))[0]
            crop_name = f"{stem}_obj{object_index}_{class_key}.jpg"
            crop.save(os.path.join(args.save_crops_dir, crop_name))

        occluded, raw_output = call_qwen_obstruction(crop, class_name, model, processor)
        if occluded is None:
            occluded = False
            parse_status = "parse_failed"
        else:
            parse_status = "ok"

        stats[class_key]["total"] += 1
        if occluded:
            stats[class_key]["occluded"] += 1
            if args.drew:
                save_occluded_crop(
                    crop,
                    image_path,
                    class_key,
                    object_index,
                    (xmin, ymin, xmax, ymax),
                    args.output,
                )

        records.append(
            {
                "image": image_path,
                "xml": xml_path,
                "object_index": object_index,
                "class": class_name,
                "bbox": [xmin, ymin, xmax, ymax],
                "occluded": occluded,
                "status": parse_status,
                "raw_output": raw_output.strip(),
            }
        )

        print(
            f"{os.path.basename(image_path)} obj={object_index} "
            f"class={class_name} bbox={(xmin, ymin, xmax, ymax)} occluded={str(occluded).lower()}"
        )
        matched_count += 1
        object_index += 1

    if matched_count == 0:
        print(f"未找到指定类别 object: {xml_path}")


def write_txt(txt_path, records, stats):
    output_dir = os.path.dirname(os.path.abspath(txt_path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("image\txml\tobject_index\tclass\tbbox\toccluded\tstatus\n")
        for item in records:
            f.write(
                "{image}\t{xml}\t{object_index}\t{class_name}\t{bbox}\t{occluded}\t{status}\n".format(
                    image=item["image"],
                    xml=item["xml"],
                    object_index=item["object_index"],
                    class_name=item["class"],
                    bbox=",".join(str(v) for v in item["bbox"]),
                    occluded=str(item["occluded"]).lower(),
                    status=item["status"],
                )
            )

        f.write("\n遮挡率统计\n")
        f.write("class\ttotal\toccluded\tobstruction_rate\n")
        for class_name in sorted(stats):
            total = stats[class_name]["total"]
            occluded = stats[class_name]["occluded"]
            rate = occluded / total if total else 0.0
            f.write(f"{class_name}\t{total}\t{occluded}\t{rate:.6f}\n")


def process(args):
    classes = normalize_classes(args.classes)
    if not classes:
        raise ValueError("--classes 至少需要输入一个类别")

    pairs = build_pairs(args.input_image, args.input_xml)
    if not pairs:
        raise FileNotFoundError("未找到可处理的 image/xml 对")

    model, processor = load_qwen_model(args.model_path)
    records = []
    stats = defaultdict(lambda: {"total": 0, "occluded": 0})

    for image_path, xml_path in tqdm(pairs):
        process_pair(image_path, xml_path, classes, model, processor, args, records, stats)

    write_txt(args.txt, records, stats)
    print(f"结果已写入: {args.txt}")
    for class_name in sorted(stats):
        total = stats[class_name]["total"]
        occluded = stats[class_name]["occluded"]
        rate = occluded / total if total else 0.0
        print(f"class={class_name}, total={total}, occluded={occluded}, obstruction_rate={rate:.6f}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="使用本地 Qwen3-VL 判断 XML 中指定类别 object 是否被遮挡，并统计遮挡率。"
    )
    parser.add_argument("--model_path", type=str, default="/defaultShare/AIGC_DEMO/Large_Models/Qwen-VL/Qwen3-VL-8B-Instruct", help="本地 Qwen3-VL 权重文件夹路径")
    parser.add_argument("--input_image", type=str, required=True, help="图片绝对路径，或图片目录绝对路径")
    parser.add_argument("--input_xml", type=str, required=True, help="XML 绝对路径，或 XML 目录绝对路径")
    parser.add_argument("--classes", nargs="+", required=True, help="需要判断遮挡的类别，可输入多个，例如 --classes cyclist person")
    parser.add_argument("--txt", type=str, required=True, help="输出 txt 结果路径")
    parser.add_argument("--expand_pixels", type=int, default=2, help="裁剪 bbox 时向外扩展的像素")
    parser.add_argument("--area", type=int, default=2500, help="bbox 像素面积阈值，小于该值的框不输入模型也不统计")
    parser.add_argument("--save_crops_dir", type=str, default="", help="可选，保存裁剪小图的目录")
    parser.add_argument("--drew", action="store_true", help="开启后，将判定为遮挡的 object 裁剪图保存到 --output")
    parser.add_argument("--output", type=str, default="", help="--drew 模式下保存遮挡裁剪图的输出目录")
    args = parser.parse_args()
    if args.drew and not args.output:
        parser.error("启动 --drew 模式时必须指定 --output")
    return args


if __name__ == "__main__":
    process(parse_args())
