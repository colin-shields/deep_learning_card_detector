"""
Extracts the bounding boxes from annotated detection dataset and saves them in the same output directory structure:
    cropped_dataset
     |- train
     |   `- Card
     |       |- images
     |       `- ...
     |- test
     |   `- Card
     |       |- images
     |       `- ...
     `- valid
         `- Card
             |- images
             `- ...

To train classifier, the extracted crops must be manually combined then sorted into subfolders by class:
    classification
     |- UnoFront
     |- UnoBack
     |- StandardFront
     `- StandardBack
"""

import os
import cv2
import supervision as sv


if __name__ == '__main__':

    for kind in ['train', 'test', 'valid']:

        # detection_no_aug contains detection images without data augmentation
        dataset = sv.DetectionDataset.from_yolo(
            images_directory_path=f"detection_no_aug/{kind}/images",
            annotations_directory_path=f"detection_no_aug/{kind}/labels",
            data_yaml_path="detection_no_aug/data.yaml",
        )

        output_dir = f"cropped_dataset/{kind}"

        for image_path, image, annotations in dataset:
            base_name = os.path.splitext(os.path.basename(image_path))[0]

            for idx, (xyxy, class_id) in enumerate(zip(annotations.xyxy, annotations.class_id)):
                class_name = dataset.classes[class_id]

                # Create a subfolder for each class (standard image classification structure)
                class_folder = os.path.join(output_dir, class_name)
                os.makedirs(class_folder, exist_ok=True)

                # Extract the crop and save it
                crop = sv.crop_image(image=image, xyxy=xyxy)
                save_path = os.path.join(class_folder, f"{base_name}_crop_{idx}.jpg")
                cv2.imwrite(save_path, crop)
