# FastH3

MiniMax-H3 和 Pika-H3-Flex 的独立 C++17 / CUDA 音视频引擎。提供异步 HTTP 服务 `fasth3`、单次生成程序 `fasth3-generate`、本地工作台和 FastPlugin 能力发现。支持文本、首帧、尾帧、首尾帧和有序参考素材条件。视频编码为 H.264，音轨为立体声 AAC，封装为 MP4。

源自 [FastLLM 78e13179](https://github.com/ztxz16/fastllm/tree/78e13179c21f34b5a4fd8f0cefb5c4a0bf692ef9)。共享张量、视觉预处理和量化实现随仓库提供，编译和运行都无需 FastLLM、FastH3Image、Torch、Diffusers 或 Python。FFmpeg / ffprobe 负责媒体编解码。来源和许可证见 [NOTICE](NOTICE) 和 [第三方声明](THIRD_PARTY.txt)。模型需自行准备。

## 安装

Linux、CMake 3.24+、C++17、CUDA Toolkit、cuBLAS、Ninja、带 libx264 与 AAC 的 ffmpeg、ffprobe。多卡运行需要 NCCL。以下示例使用 RTX PRO 5000 Blackwell 和 CUDA 13.5。请根据 GPU 修改架构，CUDA 13 下的 120 使用 120f。

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j 8
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/dist"
```

构建目录中的服务从 `build/assets` 读取工作台，安装版从 `dist/share/fasth3` 读取。迁移时保留 `bin` 和 `share` 的相对位置。可在安装后单独验证命令行、工作台、鉴权和分段下载，不需要模型。

```bash
python3 test/test_cli.py dist/bin/fasth3 dist/bin/fasth3-generate
python3 test/minimax_h3/test_server.py dist/bin/fasth3
```

只在本机部署时可加 `-DH3_NATIVE=ON`。使用 Python 3 标准库运行 HTTP 回归和基准，原生推理进程不依赖它。可选 `-DH3_CUTLASS_DIR=/path/to/cutlass -DH3_SM120=ON` 启用 SM120 专用的 FP8、NVFP4 路径。保留上游的视频量化清单、GGUF、TP、SP 和流式权重路径，当前性能对照以单卡 BF16 为准。

## 模型

| 入口 | 参数 | 说明 |
| --- | --- | --- |
| MiniMax-H3 | `--model /models/MiniMax-H3` | 完整视频基座，默认 50 步 |
| Pika-H3-Flex | `--model /models/Pika-H3-Flex` | 含 fl2va/、ref2va/ 和 base_model/ 的六步适配器目录 |
| 适配器与基座分开 | `--model /models/Pika-H3-Flex --base-model /models/MiniMax-H3` | 可直接引用同一份基座 |
| 量化模型 | `--model /models/quant/h3_quantization.json` | 量化清单仍需完整的匹配基座 |

视频基座含 text_encoder、tokenizer、transformer、transformer_ref、vae、audio_vae。MiniMax-H3-Image 是另一套图片权重。原生 BF16 主干使用 FP32 累加，默认视频 VAE 是 FP16，音频 VAE 是 FP32。运行 72 GB 单卡示例需确保目标卡空闲。

## 在本机运行

```bash
export CUDA_VISIBLE_DEVICES=4
MODEL=/data/models/Pika-H3-Flex
./dist/bin/fasth3 --model "$MODEL" --devices 0 --host 127.0.0.1 --port 8010 --output ./fasth3-output
```

打开 [本地工作台](http://127.0.0.1:8010/demo)。服务不自动下载权重。`/health` 的 ready 表示可提交任务，首个任务仍需加载主要权重。默认回环地址无密钥，在共用主机上请加 `--api-key-file /absolute/private/key`，客户端使用 Bearer 鉴权。FastPlugin 的本机启动器自动生成私有临时密钥。

```bash
curl -fsS http://127.0.0.1:8010/v1/plugin
curl -fsS http://127.0.0.1:8010/v1/videos -H 'Content-Type: application/json' \
  -d '{"prompt":"A tiny yellow paper sailboat drifting on a forest pond, gentle water sounds.","size":"832x480","frames":124,"seed":47}'
```

提交返回 ID。使用请求的真实 ID 替换下面的 ID。

```bash
ID=video_123_1
curl -fsS "http://127.0.0.1:8010/v1/videos/$ID"
# 完成后下载。支持 Range 请求
curl -fsS "http://127.0.0.1:8010/v1/videos/$ID/content" -o clip.mp4
# 取消运行中的任务
curl -fsS -X POST "http://127.0.0.1:8010/v1/videos/$ID/cancel"
```

图生视频可用 multipart 的 `first_frame` 和可选的 `last_frame`。另外提供 `reference` 条件，不可与首尾帧混用。音频参考必须搭配图像或视频。原生 API 详见 [OpenAPI](tools/minimax_h3/openapi.json)。新服务最多四个待处理任务，历史上限 1024，文件按任务持久化。下载支持按区间读取，处理大文件时不需要预先把完整 MP4 复制到服务端内存中。

```bash
curl -fsS http://127.0.0.1:8010/v1/videos \
  -F 'prompt=A slow camera push toward the ceramic teapot. Soft room tone.' \
  -F 'first_frame=@teapot.png;type=image/png' -F size=832x480 -F frames=124 -F seed=51
```

单次生成也可使用下面的命令。请先停止占用同一张卡的 HTTP 服务。附加 `--first-frame input.png` 或 `--last-frame end.png` 指定关键帧。视频帧数为 124、141、158 直至 345，帧率固定为 24。推荐标准的 832×480 与 480×832。长视频和大分辨率须另行核对显存。

```bash
./dist/bin/fasth3-generate --model "$MODEL" --device 0 --width 832 --height 480 \
 --frames 124 --seed 47 --prompt 'A little paper boat drifting in the morning mist.' --output clip.mp4
```

## FastPlugin 和 Agent

[清单](plugin.json)编译到 `GET /v1/plugin`。FastPlugin 通过 `video_generate` 和 `video_animate` 暴露任务。后者使用已授权的图片 ID，模型不能指定宿主路径或 URL。FastPlugin 可单独运行视频服务，也能同时连接 FastH3Image。

```bash
cd ../fastplugin
node examples/with-h3.mjs --video-binary ../fasth3/dist/bin/fasth3 --video-model "$MODEL" --video-devices 0 -- \
  node cli.mjs call video_generate '{"prompt":"A paper sailboat drifts across the water.","size":"832x480","frames":124,"seed":47}'
```

## 在同一张卡对照

两个程序先后使用同一模型目录、设备和 FFmpeg。第 0 条是首条，后面三次文生视频取中位数，最后做一次首帧任务。耗时从 HTTP 提交到完整 MP4 下载，包含 50 ms 轮询和编码，校验耗时单列在计时之外。结果在每个任务目录的 results.jsonl，可比较封装、解码后视频流和 PCM 音频的 SHA-256。

```bash
python3 bench/compare.py /path/to/minimax_h3_server "$MODEL" original --old --gpu 4 --keyframe teapot.png
python3 bench/compare.py dist/bin/fasth3 "$MODEL" standalone --gpu 4 --reference original --keyframe teapot.png
python3 bench/check.py original standalone
```

最后一条命令只读取两份结果 JSONL，无需 GPU。用相同的程序版本、关键帧、提示词和 FFmpeg 复测。文件、画面或音频任一项哈希不同，命令会列出差异并以非零状态退出。

## GPU 架构与验证

使用 CUDA 12.8 与 Ninja 可以在同一个 Linux 构建里包含六种架构的机器码。只需部署一款卡时，传入单个架构号即可。CUDA 13 工具链不再生成 SM70 机器码。

```bash
cmake -S . -B build-multi -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES='70-real;75-real;80-real;86-real;89-real;120-real'
cmake --build build-multi -j8
CUDA_VISIBLE_DEVICES=0,1 ctest --test-dir build-multi --output-on-failure
cmake --install build-multi --prefix "$PWD/dist"
```

- SM70/75 跑原始 BF16 权重时保留存储格式，矩阵乘采用带缩放的 FP16 和 FP32 累加，注意力按块计算。输出和 SM80+ 的原生 BF16 路径可能有数值差异。
- SM80/86/89/120 保留原生 BF16 路径。六架构覆盖指的是原始权重，不承诺所有量化格式。多卡需要匹配的 NCCL 库。换卡数可能改变浮点归约顺序。
- `-DFASTDIT_TEST_LEGACY=ON` 只用于在新卡验证兼容算子，不模拟旧卡的速度、显存和驱动。部署时保持关闭。生成包的编译参数记录在 `share/fasth3/BUILD.txt`。
- 架构兼容不代表显存足够。启动前要分别核对 GPU 显存、主机内存和权重大小。本文性能数据来自 SM120，其他架构需要真机复测。

Pika-H3-Flex 和 MiniMax-H3 的多卡入口为 `--devices 0,1`。原始 BF16 权重在多卡自动模式下选 TP。测速包括混流和下载，首个请求会加载权重。

Pika-H3-Flex 在 RTX PRO 5000 72 GB 上生成 832×480、124 帧、6 步视频，单卡、双卡 TP、四卡 TP 的热跑中位数分别为 33.10、21.00、16.08 秒。双卡保持默认 TP，显式 SP 在视频解码时超出显存。四卡且显存充足时可以用 `--devices 0,1,2,3 --parallel-mode sp`，同场景约 11.62 秒，末次请求结束时最高单卡占用 59.2 GiB。更长视频、更高分辨率以及不同权重需要单独核对显存预算。
