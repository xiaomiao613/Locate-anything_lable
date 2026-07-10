# LocateAnything 本地 VOC 预标注工具

这个仓库当前主要用于本地批量预标注，不按原项目的 Docker 网页端流程使用。核心脚本是
[`scripts/prelabel_voc.py`](scripts/prelabel_voc.py)，它会调用本地
LocateAnything-3B 模型，对图片批量生成 Pascal VOC 格式的 `xml` 标注文件。

## 主要用途

- 批量扫描数据集中的图片目录。
- 按指定类别 prompt 调用本地 LocateAnything-3B 推理。
- 在图片目录同级生成 Pascal VOC `Annotations/*.xml`。
- 生成的 XML 可以继续用 LabelImg、CVAT 或其他 VOC 工具人工复核和修正。

## 模型准备

可以使用仓库里的下载脚本下载模型，也可以直接使用已经下载好的本地模型目录。

```powershell
python scripts\downloading.py --output-dir \models\LocateAnything-3B
```

网络不稳定时可以指定 Hugging Face 镜像：

```powershell
python scripts\downloading.py --output-dir \models\LocateAnything-3B --endpoint https://hf-mirror.com
```

## 数据目录约定

脚本的输入是数据集根目录，不是单张图片。默认会在输入根目录下递归查找所有名为 `images` 的文件夹，然后在每个
`images` 的同级创建 `Annotations` 文件夹。

示例结构：

```text
\dataset_root
├── batch_001
│   ├── images
│   │   ├── 000001.jpg
│   │   └── 000002.jpg
│   └── Annotations
│       ├── 000001.xml
│       └── 000002.xml
└── batch_002
    ├── images
    │   └── 000003.jpg
    └── Annotations
        └── 000003.xml
```

支持的图片后缀：`.jpg`、`.jpeg`、`.png`、`.webp`。

## 本地批量预标注

常用命令：

```powershell
python scripts\prelabel_voc.py \dataset_root `
  --model-path \models\LocateAnything-3B `
  --device 0 `
  --prompt "person, car, dog" `
  --image_folder images `
  --output_folder Annotations `
  --mode hybrid
```

输出规则：

- 每张图片生成一个同名 `.xml`。
- XML 坐标会被限制在图片宽高范围内。
- 如果模型输出了 `<ref>` 标签，会优先使用模型返回的类别名。
- 如果模型没有返回类别名，且 `--prompt` 只有一个类别，则使用该类别名；否则使用 `object`。
- 已存在的 XML 默认不覆盖，需要重新生成时加 `--overwrite`。

只标注单类并覆盖旧结果：

```powershell
python scripts\prelabel_voc.py \dataset_root `
  --model-path \models\LocateAnything-3B `
  --prompt "helmet" `
  --overwrite
```

多类别从零开始进行预标注：
```powershell
python scripts\prelabel_voc.py \dataset_root `
  --model-path \models\LocateAnything-3B `
  --prompt "person, bicycle" `
  --image_folder JPEGImages `
  --output_folder labels_xml
```

## mhr_tool 工具速查

`mhr_tool` 里是一些数据整理和标注后处理脚本，按需使用即可。

| 脚本 | 用途 |
| --- | --- |
| `mhr_tool\object_rename.py` | 批量修改 VOC XML 中的 `<object><name>` 类别名。 |
| `mhr_tool\copy_folder_txt.py` | 从 txt 读取文件夹名，在输入根目录中查找同名文件夹并复制到输出目录。 |
| `mhr_tool\copy_2_tar.py` | 递归查找指定名称的目录，例如 `images`，并批量打成 `.tar`。 |
| `mhr_tool\untar.py` | 递归查找指定 `.tar` 文件名并批量解压。 |
| `mhr_tool\jetter_jiru.py` | 汇总多个 jitter 评估 txt 中的 `jitter_rate`。 |
| `mhr_tool\qwen.py` | 使用本地 Qwen3-VL 辅助判断 XML 中指定类别目标是否被遮挡。 |
