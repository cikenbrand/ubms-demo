# Third-party notices

UBMS uses [Ultralytics](https://github.com/ultralytics/ultralytics), its YOLO architecture and its COCO-pretrained `yolo11n-seg.pt` checkpoint. The bundled bubble detector is fine-tuned from that architecture. The installed Ultralytics package lists AGPL-3.0. See the [upstream licence](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) and [licensing options](https://www.ultralytics.com/license) when preparing a distribution.

The semantic network uses PyTorch. The runtime also depends on torchvision, OpenCV, SciPy, NumPy, PyAV, FFmpeg, FastAPI and Uvicorn. The exact top-level dependencies are listed in `requirements.txt`. Video codec availability depends on the PyAV build.

The web client uses React, Lucide, Inter, JetBrains Mono and Barlow Condensed. The production build includes licence texts for the shipped font and UI packages in `/assets/licenses.txt`.

No source footage, training datasets or user uploads are distributed with this project.
