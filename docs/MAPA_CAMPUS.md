# Mapa 3D do Campus Muzambinho e pontos quentes

Objetivo: gravar com o celular, durante algumas horas, em vários pontos do IFSULDEMINAS
Campus Muzambinho (BR-146, km 35) e ver no mapa onde as infrações se concentram.

## Como usar

1. **Gravar** em cada ponto (celular parado, de preferência no tripé). Anote o local.
2. **Subir o vídeo**:
   - card **Mapa do campus** → **Enviar vídeos** (operador/admin): escolha vários arquivos de uma vez;
     são processados um de cada vez. Com "Detectar o local", o sistema usa o **GPS gravado no vídeo**
     (átomo ISO 6709 do iPhone/Android) e, se não houver, o **nome do arquivo**: `eng_agronomica_03.mp4`
     → Prédio Pedagógico da Engenharia Agronômica (apelidos: `info`, `rest`, `eng`, `adm`, `biblio`...).
     O ponto vai para a rua mais próxima do prédio, e os cortes do mesmo lugar (`_01`, `_02`...) se
     somam no mesmo `celular:<nome>`. Sem GPS nem prédio reconhecido, o vídeo entra em
     **Vídeos sem local** (ao lado do mapa), com **Marcar** (mantém os vídeos já enviados) e
     **Descartar**. O mesmo prédio é sempre o mesmo ponto (`celular:<prédio>`), venha do nome, do GPS
     ou do mapa; um ponto já marcado (ou corrigido à mão) não é movido por envios novos, só recebe os
     vídeos. Nomes genéricos de celular (`IMG_1234`, `PXL_…`, `VID-…-WA0003`) não se agrupam.
     **Parar** interrompe o vídeo atual e não envia os seguintes. Ou "Marcar no mapa" um ponto para a
     leva toda;
   - aba **Vídeo** do painel → "Marcar no mapa 3D" → clique no ponto exato ou escolha o prédio de
     referência → Iniciar processamento. O `camera_id` vira `celular:<local>` automaticamente; ou
   - copiar para `videos_local/`, escolher em **Monitoramento** (aparece como "Vídeo gravado: …")
     e usar o botão "Marcar no mapa 3D" que surge logo abaixo dos controles.
3. **Ver os pontos quentes** no card **Mapa do campus**: cor/tamanho = infrações no local (ou por
   hora gravada, para comparar pontos com tempos de gravação diferentes). Filtros por tipo de
   infração e período. Clique num ponto para ver o detalhe por tipo, um exemplo do local (rostos e
   placas borrados, quando houver) e, para operador/admin, os vídeos enviados ali.
4. **Tour de abertura**: na 1ª vez que o mapa aparece na sessão, uma volta curta (~10 s) pelo campus
   termina parada, enquadrando os pontos quentes, com o calor surgindo aos poucos e um resumo (locais,
   infrações, onde há mais). Não gira sem parar, de propósito: distrai num painel de trabalho, gasta
   GPU em máquina fraca e atrapalha clicar. Qualquer clique, toque, rolagem ou tecla no mapa para a volta;
   "Pular" vai direto à vista final; com "reduzir movimento" no sistema não há animação. O botão
   **Tour** repete (útil na apresentação).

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
- `POST /api/upload/video` aceita `lat`, `lon`, `place` opcionais, ou `auto_location=true` (GPS do
  vídeo ou nome do arquivo; responde `location_source` = `gps`, `nome` ou `null` = ficou sem local)
- `hotspots` devolve também `pending`: vídeos enviados sem local (fora do mapa até marcar)

Para atualizar os prédios: baixar de novo a área do OSM (bbox ≈ −46,542 −21,364 −46,515 −21,340) e
regerar o GeoJSON; prédios novos podem ser desenhados no próprio OpenStreetMap.
