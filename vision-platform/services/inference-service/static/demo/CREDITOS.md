# Imagens de exemplo da área de teste

Imagens usadas em `/teste` para mostrar a detecção. Vêm de datasets públicos do
Roboflow Universe, licença **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/).
Não são imagens do Campus Muzambinho nem dos vídeos gravados no TCC.

| Arquivo | Dataset | Autor (Roboflow Universe) |
|---|---|---|
| moto-sem-capacete-1 a 4, moto-3-pessoas-1 a 3 | Helmet Detector 3 (v3) — https://universe.roboflow.com/hayroo/helmet-detector-3 | hayroo |
| carro-sem-cinto-2 | seatbelt (v1) — https://universe.roboflow.com/tech-monitoring/seatbelt-1gp0l | tech-monitoring |
| carro-sem-cinto-1, 3, 4 | SeatBelt (v3) — https://universe.roboflow.com/graduation-project-jdetc/seatbelt-eamrb | graduation-project-jdetc |

Alterações: nas imagens de cinto, as **placas** e as faixas de texto da câmera (data, placa, tipo de
infração) foram **borradas**; o resto não foi mexido. As de capacete não foram alteradas. Foram escolhidas
imagens sem caixas desenhadas (parte desses datasets traz as anotações gravadas na própria foto).
Parte delas foi usada no treino dos modelos; servem de demonstração, não de avaliação.

## Exemplos de infração em vídeo (`infracao-*.jpg`)

Quadros de uma gravação de 4 min (10/12/2026, noite) da câmera pública do cruzamento de Tubarão (SC),
a mesma aberta em "Câmeras públicas ao vivo" (`tubarao_cruzamento`). Não são imagens do campus.
Nenhum carro cometeu estas infrações na gravação: em cada exemplo uma regra foi desenhada ou trocada
(semáforo lido como vermelho, sentido invertido, linha/zona desenhada, tempo de estacionamento de 15 s)
e o sistema reprocessou o vídeo; as caixas e rótulos são os que ele desenha. A faixa "SIMULACAO"
fica gravada na imagem. Placas não são legíveis nessa resolução.
