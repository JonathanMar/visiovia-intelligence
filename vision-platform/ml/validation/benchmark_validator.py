import os
import sys
import time
import sqlite3
import tempfile
from typing import Dict, List, Any

class BenchmarkValidator:
    """
    Validador de Desempenho de Sistema e API para o TCC.
    Avalia latência da API REST, taxa de escrita no SQLite e utilização do sistema.
    """

    @staticmethod
    def benchmark_database_write(num_records: int = 1000) -> Dict[str, Any]:
        """
        Mede a velocidade de gravação de detecções no SQLite (WAL mode).
        """
        temp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        temp_db.close()
        db_path = temp_db.name

        try:
            conn = sqlite3.connect(db_path)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    timestamp DATETIME NOT NULL,
                    label TEXT NOT NULL,
                    category TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    bbox_x1 REAL, bbox_y1 REAL, bbox_x2 REAL, bbox_y2 REAL,
                    frame_path TEXT
                );
            """)
            conn.commit()

            start_t = time.perf_counter()
            cursor = conn.cursor()
            
            records = [
                (f"cam-{(i%3)+1}", "2026-10-05 10:00:00", "car" if i%2==0 else "person", "vehicle" if i%2==0 else "person", 0.92, 0.1, 0.2, 0.5, 0.6, "/data/frames/frame.jpg")
                for i in range(num_records)
            ]

            cursor.executemany("""
                INSERT INTO detections (camera_id, timestamp, label, category, confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2, frame_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, records)
            conn.commit()

            elapsed = time.perf_counter() - start_t
            records_per_sec = num_records / elapsed if elapsed > 0 else 0.0

            # Mede leitura
            start_read_t = time.perf_counter()
            cursor.execute("SELECT COUNT(*), category FROM detections GROUP BY category")
            query_results = cursor.fetchall()
            read_elapsed_ms = (time.perf_counter() - start_read_t) * 1000.0

            conn.close()

            return {
                "num_records": num_records,
                "write_total_seconds": round(elapsed, 4),
                "write_throughput_records_per_sec": round(records_per_sec, 2),
                "avg_write_latency_ms_per_record": round((elapsed / num_records) * 1000.0, 3),
                "read_query_latency_ms": round(read_elapsed_ms, 3),
                "query_group_summary": dict(query_results)
            }
        finally:
            if os.path.exists(db_path):
                try:
                    os.remove(db_path)
                except Exception:
                    pass

    @staticmethod
    def benchmark_api_endpoints() -> Dict[str, Any]:
        """
        Executa testes de latência e disponibilidade dos endpoints FastAPI via TestClient.
        """
        service_path = os.path.join(os.path.dirname(__file__), "../../services/inference-service")
        if service_path not in sys.path:
            sys.path.insert(0, os.path.abspath(service_path))

        test_db_path = os.path.abspath(os.path.join(tempfile.gettempdir(), "visiovia_benchmark_api.db"))
        os.environ["SQLITE_PATH"] = test_db_path
        os.environ["RTSP_URL"] = "rtsp://test:test@localhost/stream"

        try:
            import importlib.util
            from fastapi.testclient import TestClient

            main_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../services/inference-service/main.py"))
            spec = importlib.util.spec_from_file_location("inference_main", main_path)
            inference_main = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(inference_main)
            app = inference_main.app

            # Inicializa esquema do banco para os endpoints de teste
            from infrastructure.database.database import engine, Base
            from infrastructure.database.models import DetectionModel
            Base.metadata.create_all(bind=engine)

            client = TestClient(app, raise_server_exceptions=False)
        except Exception as e:
            return {"status": "error", "message": f"Erro ao importar FastAPI ou TestClient: {str(e)}"}

        endpoints = [
            ("/health/live", "GET"),
            ("/health/ready", "GET"),
            ("/api/stats", "GET"),
            ("/api/timeline?hours=24", "GET"),
            ("/api/detections?limit=10", "GET"),
        ]

        endpoint_results = []
        for path, method in endpoints:
            latencies = []
            status_codes = []

            for _ in range(20):
                t0 = time.perf_counter()
                if method == "GET":
                    resp = client.get(path)
                lat_ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(lat_ms)
                status_codes.append(resp.status_code)

            avg_lat = sum(latencies) / len(latencies)
            endpoint_results.append({
                "endpoint": path,
                "method": method,
                "status_code": status_codes[-1],
                "avg_latency_ms": round(avg_lat, 2),
                "min_latency_ms": round(min(latencies), 2),
                "max_latency_ms": round(max(latencies), 2)
            })

        return {
            "status": "success",
            "endpoints": endpoint_results
        }
