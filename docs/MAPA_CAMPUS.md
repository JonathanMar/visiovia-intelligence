# Mapa 3D do Campus Muzambinho e pontos quentes

Objetivo: gravar com o celular, durante algumas horas, em vários pontos do IFSULDEMINAS
Campus Muzambinho (BR-146, km 35) e ver no mapa onde as infrações se concentram.

## Como usar

1. **Gravar** em cada ponto (celular parado, de preferência no tripé). Anote o local.
2. **Subir o vídeo**:
   - aba **Vídeo** do painel → "Marcar no mapa 3D" → clique no ponto exato ou escolha o prédio de
     referência → Iniciar processamento. O `camera_id` vira `celular:<local>` automaticamente; ou
   - copiar para `videos_local/`, escolher em **Monitoramento** (aparece como "Vídeo gravado: …")
     e usar o botão "Marcar no mapa 3D" que surge logo abaixo dos controles.
3. **Ver os pontos quentes** no card **Mapa do campus**: cor/tamanho = infrações no local (ou por
   hora gravada, para comparar pontos com tempos de gravação diferentes). Filtros por tipo de
   infração e período. Clique num ponto para ver o detalhe por tipo.

Infrações que a validação humana marcou como **erro** não contam. Pontos com o mesmo `camera_id`
se somam (gravar várias vezes no mesmo local com o mesmo id acumula horas e infrações).

## Dados

| O quê | Onde |
|---|---|
| Prédios (com altura), vias, quadras | `static/campus_muzambinho.geojson`, extraído do OpenStreetMap (ODbL) em 2026-12-08. Altura = `building:levels` × 3,6 m + 1 m |
| Satélite | Esri World Imagery (tiles, carregados pelo navegador) |
| Relevo 3D | AWS Terrain Tiles (Terrarium, SRTM), exagero 1,4× |
| Local de cada câmera/vídeo | `validacao/locais_campus.json` (`CAMPUS_LOCATIONS_PATH`) |
| Biblioteca do mapa | MapLibre GL 5 (CDN com SRI), carregada só quando o card do mapa aparece |

## API

- `GET /api/campus/map` — GeoJSON do campus
- `GET /api/campus/places` — prédios/áreas com nome (referências)
- `GET /api/campus/locations` — locais marcados
- `PUT /api/campus/locations` — `{camera_id, lat, lon, place?, note?}` (operador/admin; auditado)
- `DELETE /api/campus/locations?camera_id=` — tira do mapa (as detecções continuam)
- `GET /api/campus/hotspots?hours=&category=` — infrações por local, horas gravadas e taxa por hora
- `POST /api/upload/video` aceita `lat`, `lon`, `place` opcionais

Para atualizar os prédios: baixar de novo a área do OSM (bbox ≈ −46,542 −21,364 −46,515 −21,340) e
regerar o GeoJSON; prédios novos podem ser desenhados no próprio OpenStreetMap.
