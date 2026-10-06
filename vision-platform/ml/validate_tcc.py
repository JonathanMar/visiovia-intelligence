#!/usr/bin/env python3
"""
===============================================================================
VisioVia Intelligence — Validador Principal para TCC
===============================================================================
Executa a validação experimental completa do sistema:
 1. Validação de Imagens (Detecções, Bounding Boxes, % de Acerto, Precisão, Revogação)
 2. Validação de Vídeo (Stream/Arquivo, FPS em tempo real, anotações e contadores)
 3. Benchmark de Banco de Dados (Throughput de escrita no SQLite WAL)
 4. Benchmark de API REST (Latência dos Endpoints FastAPI)
 5. Geração de Relatórios Formais (tcc_validation_report.md e tcc_validation_report.html)
===============================================================================
"""

import os
import sys
import argparse
import json

# Adiciona caminhos do projeto ao sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVICE_DIR = os.path.join(BASE_DIR, "../services/inference-service")

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
if SERVICE_DIR not in sys.path:
    sys.path.insert(0, SERVICE_DIR)

from ml.validation.detector_adapter import ValidationDetectorAdapter
from ml.validation.image_validator import ImageValidator
from ml.validation.video_validator import VideoValidator
from ml.validation.benchmark_validator import BenchmarkValidator
from ml.validation.report_generator import ReportGenerator
from ml.validation.demo_generator import DemoDataGenerator

def parse_args():
    parser = argparse.ArgumentParser(description="VisioVia Intelligence — Validador de TCC")
    parser.add_argument("--images-dir", type=str, default=None, help="Diretório com imagens de teste")
    parser.add_argument("--video", type=str, default=None, help="Caminho para arquivo de vídeo MP4/AVI")
    parser.add_argument("--output-dir", type=str, default="tcc_validation_results", help="Diretório para salvar resultados da validação")
    parser.add_argument("--model-path", type=str, default=None, help="Caminho para modelo ONNX customizado")
    parser.add_argument("--max-video-frames", type=int, default=150, help="Número máximo de frames a processar no vídeo")
    return parser.parse_args()

def main():
    args = parse_args()
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    img_out_dir = os.path.join(output_dir, "images")
    vid_out_dir = os.path.join(output_dir, "videos")

    print("=" * 80)
    print(" 🚀 INICIANDO VALIDAÇÃO EXPERIMENTAL PARA TCC — VISIOVIA INTELLIGENCE")
    print("=" * 80)

    # 1. Preparação dos dados de teste
    gt_map = None
    images_dir = args.images_dir
    video_path = args.video

    if not images_dir or not os.path.exists(images_dir) or not video_path or not os.path.exists(video_path):
        print("\n[+] Gerando dataset de demonstração sintético para validação...")
        demo_data = DemoDataGenerator.generate_demo_dataset(
            output_img_dir=os.path.join(output_dir, "samples/images"),
            output_video_path=os.path.join(output_dir, "samples/traffic_demo.mp4"),
            num_images=10,
            num_video_frames=120
        )
        if not images_dir or not os.path.exists(images_dir):
            images_dir = demo_data["images_dir"]
            gt_map = demo_data["ground_truths"]
        if not video_path or not os.path.exists(video_path):
            video_path = demo_data["video_path"]

    # 2. Inicialização do detector
    detector = ValidationDetectorAdapter(model_path=args.model_path)
    if detector.is_real:
        print("[✓] Detector ONNX real carregado com sucesso.")
    else:
        print("[i] Executando em modo de validação visual adaptativo.")

    # 3. Validação de Imagens
    print(f"\n📸 [1/4] Processando e validando conjunto de imagens: {images_dir}")
    img_validator = ImageValidator(detector=detector, output_dir=img_out_dir)
    img_results = img_validator.validate_directory(images_dir, ground_truths_map=gt_map)
    print(f"    - Imagens processadas: {img_results['total_images_processed']}")
    print(f"    - Latência média por imagem: {img_results['performance']['avg_latency_ms']} ms")
    print(f"    - FPS de inferência em imagem: {img_results['performance']['fps']} FPS")

    if img_results.get("overall_metrics"):
        m = img_results["overall_metrics"]
        print(f"    - % de Acerto (Accuracy): {m['accuracy_percentage']}%")
        print(f"    - Precisão (Precision):   {m['precision_percentage']}%")
        print(f"    - Revogação (Recall):     {m['recall_percentage']}%")
        print(f"    - F1-Score:               {m['f1_score']}")

    # 4. Validação de Vídeo
    print(f"\n📹 [2/4] Processando e anotando fluxo de vídeo: {video_path}")
    vid_validator = VideoValidator(detector=detector, output_dir=vid_out_dir)
    vid_results = vid_validator.validate_video(video_path, max_frames=args.max_video_frames)
    print(f"    - Frames processados: {vid_results['frames_processed']}")
    print(f"    - Resolução: {vid_results['resolution']}")
    print(f"    - FPS médio no vídeo: {vid_results['performance']['fps']} FPS")
    print(f"    - Vídeo anotado gerado em: {vid_results['video_output']}")

    # 5. Benchmark de Banco de Dados
    print("\n⚡ [3/4] Executando benchmark de banco de dados SQLite (WAL mode)...")
    db_benchmark = BenchmarkValidator.benchmark_database_write(num_records=2000)
    print(f"    - Registros de teste inseridos: {db_benchmark['num_records']}")
    print(f"    - Throughput de escrita: {db_benchmark['write_throughput_records_per_sec']} reg/s")
    print(f"    - Latência de leitura de resumo: {db_benchmark['read_query_latency_ms']} ms")

    # 6. Benchmark de API REST
    print("\n🌐 [4/4] Executando testes de latência e saúde dos Endpoints API REST...")
    api_benchmark = BenchmarkValidator.benchmark_api_endpoints()
    if api_benchmark.get("status") == "success":
        for ep in api_benchmark["endpoints"]:
            print(f"    - {ep['method']} {ep['endpoint']:<25} | Status: {ep['status_code']} | Latência: {ep['avg_latency_ms']} ms")

    # 7. Compilação e Geração de Relatórios
    report_data = {
        "image_validation": img_results,
        "video_validation": vid_results,
        "db_benchmark": db_benchmark,
        "api_benchmark": api_benchmark
    }

    md_report_path = os.path.join(output_dir, "tcc_validation_report.md")
    html_report_path = os.path.join(output_dir, "tcc_validation_report.html")
    json_data_path = os.path.join(output_dir, "tcc_validation_metrics.json")

    ReportGenerator.generate_markdown_report(report_data, output_file=md_report_path)
    ReportGenerator.generate_html_report(report_data, output_file=html_report_path)

    with open(json_data_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 80)
    print(" 🎉 VALIDAÇÃO DO TCC CONCLUÍDA COM SUCESSO!")
    print("=" * 80)
    print(f" 📄 Relatório Markdown:  {md_report_path}")
    print(f" 🌐 Relatório HTML:      {html_report_path}")
    print(f" 📊 Dados Brutos JSON:   {json_data_path}")
    print(f" 🖼️ Imagens Anotadas:   {img_out_dir}")
    print(f" 📹 Vídeo Anotado:       {vid_out_dir}")
    print("=" * 80)

if __name__ == "__main__":
    main()
