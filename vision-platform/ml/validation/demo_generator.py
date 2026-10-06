import os
import cv2
import numpy as np

from typing import Tuple, List, Dict, Any

class DemoDataGenerator:
    """
    Gerador de dados sintéticos de teste (imagens e vídeos de tráfego) para validação do TCC.
    Permite validar todo o pipeline visual imediatamente sem precisar de uma câmera IP real conectada.
    """

    @staticmethod
    def create_synthetic_traffic_image(width=640, height=480, frame_idx=0) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        # Cria imagem com fundo de asfalto/rua
        img = np.zeros((height, width, 3), dtype=np.uint8)
        img[:] = (60, 64, 67) # Cor de asfalto

        # Faixas da pista (amarela e branca)
        cv2.line(img, (width // 2, 0), (width // 2, height), (0, 215, 255), 4) # Linha amarela central
        cv2.line(img, (20, 0), (20, height), (255, 255, 255), 2)
        cv2.line(img, (width - 20, 0), (width - 20, height), (255, 255, 255), 2)

        # Calçada
        cv2.rectangle(img, (0, 0), (80, height), (120, 120, 120), -1)

        ground_truths = []

        # 1. Veículo (Carro) em movimento
        car_y = (100 + frame_idx * 15) % (height - 100)
        car_x = width // 2 + 40
        cv2.rectangle(img, (car_x, car_y), (car_x + 100, car_y + 140), (40, 40, 200), -1)
        cv2.rectangle(img, (car_x + 10, car_y + 20), (car_x + 90, car_y + 120), (180, 180, 180), -1)
        cv2.putText(img, "CAR", (car_x + 25, car_y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        ground_truths.append({
            "label": "car",
            "category": "vehicle",
            "bbox": [car_x / width, car_y / height, (car_x + 100) / width, (car_y + 140) / height]
        })

        # 2. Motocicleta + Capacete
        moto_y = (height - 150 - frame_idx * 10) % (height - 120)
        moto_x = width // 2 - 120
        cv2.rectangle(img, (moto_x, moto_y), (moto_x + 50, moto_y + 90), (0, 140, 255), -1)
        cv2.circle(img, (moto_x + 25, moto_y + 15), 12, (255, 0, 0), -1) # Capacete
        cv2.putText(img, "MOTO", (moto_x + 5, moto_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        ground_truths.append({
            "label": "motorcycle",
            "category": "motorcycle",
            "bbox": [moto_x / width, moto_y / height, (moto_x + 50) / width, (moto_y + 90) / height]
        })

        # 3. Pedestre na calçada
        ped_y = (80 + frame_idx * 8) % (height - 60)
        ped_x = 35
        cv2.circle(img, (ped_x, ped_y), 10, (200, 200, 200), -1) # Cabeça
        cv2.rectangle(img, (ped_x - 8, ped_y + 10), (ped_x + 8, ped_y + 40), (0, 200, 0), -1) # Corpo

        ground_truths.append({
            "label": "person",
            "category": "person",
            "bbox": [(ped_x - 12) / width, (ped_y - 12) / height, (ped_x + 12) / width, (ped_y + 42) / height]
        })

        return img, ground_truths

    @classmethod
    def generate_demo_dataset(cls, output_img_dir="validation_samples/images", output_video_path="validation_samples/traffic_demo.mp4", num_images=10, num_video_frames=90):
        os.makedirs(output_img_dir, exist_ok=True)
        os.makedirs(os.path.dirname(output_video_path), exist_ok=True)

        gt_map = {}

        # Gera Imagens
        for i in range(num_images):
            img, gt = cls.create_synthetic_traffic_image(frame_idx=i*5)
            fname = f"sample_traffic_{i+1:02d}.jpg"
            path = os.path.join(output_img_dir, fname)
            cv2.imwrite(path, img)
            gt_map[fname] = gt

        # Gera Vídeo MP4
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_video_path, fourcc, 30.0, (640, 480))

        for f in range(num_video_frames):
            frame, _ = cls.create_synthetic_traffic_image(frame_idx=f)
            writer.write(frame)

        writer.release()

        return {
            "images_dir": output_img_dir,
            "video_path": output_video_path,
            "ground_truths": gt_map
        }
