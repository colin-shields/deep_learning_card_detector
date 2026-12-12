# Detection & Classification of Playing Cards with Deep Learning

Read through the [report](https://github.com/colin-shields/deep_learning_card_detector/blob/main/Detection%20%26%20Classification%20of%20Playing%20Cards%20with%20Deep%20Learning.pptx) or watch a [video walkthrough](https://github.com/colin-shields/deep_learning_card_detector/blob/main/Colin_Shields_s_Zoom_Meeting_(Source).mp4) of it.

This project develops a two-stage computer vision system for distinguishing between Uno cards and standard 52-deck cards, and whether they are face-up or face-down.

Both models are trained with transfer learning. The detector is trained off of the Ultralytics YOLO11s model using PyTorch, and the classifier is trained off of MobileNetV2 with TensorFlow.


## Setup

This project was developed with Python 3.13. 

Set up virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

The preprocessed datasets required to train the models are included with the repository.

To perform detection, you must first train the models by running `train_classifier.py` and `train_detector.py`. You can then test them individually with `classify.py` and `predict.py`. 

Once both have been trained, run the full pipeline:

```bash
python combined_test.py
```
