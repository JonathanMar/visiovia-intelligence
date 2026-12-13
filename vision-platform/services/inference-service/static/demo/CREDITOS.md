# Imagens de exemplo da área de teste

Imagens usadas em `/teste` para mostrar a detecção. As fotos de capacete, cinto e moto com 3 pessoas
vêm de datasets públicos do Roboflow Universe, licença **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/).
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
a mesma aberta em "Câmeras públicas ao vivo" (`tubarao_cruzamento`): transmissão pública ao vivo no
YouTube, https://www.youtube.com/watch?v=aL0NXRp-dcY. Uso educacional e não comercial, só para
demonstrar o sistema no TCC. Não são imagens do campus.
Nenhum carro cometeu estas infrações na gravação: em cada exemplo uma regra foi desenhada ou trocada
(semáforo lido como vermelho, sentido invertido, linha/zona desenhada, tempo de estacionamento de 15 s)
e o sistema reprocessou o vídeo; as caixas e rótulos são os que ele desenha. A faixa no topo de cada
imagem diz "SIMULACAO" e o que foi trocado. Placas não são legíveis nessa resolução.

## Exemplos gravados no campus (`campus-*.jpg`)

Quadros de vídeos gravados com celular para o TCC no IFSULDEMINAS Campus Muzambinho (dezembro de
2026). O nome do arquivo diz o local: Auditório, Prédio Pedagógico da Engenharia Agronômica e Prédio
Pedagógico de Informática.

Alterações: **rostos borrados** (borrão leve, só no rosto: dá para ver se a cabeça tem capacete, não
dá para reconhecer a pessoa) e **placas borradas** (todas as legíveis, inclusive de carros ao fundo).
No exemplo do motorista ao celular (`campus-predio-info-celular.jpg`), o borrão forte cobre olhos e
nariz e um mais leve cobre a boca: borrar a cabeça inteira apagava a detecção do celular (o modelo usa
a cabeça e a mão juntas). O rosto não dá para reconhecer.

Os quadros de 4K foram reduzidos para 1600 px de largura (os do Auditório já eram de 1280 px). No
ônibus escolar ao fundo, o adesivo com nome, número e telefone da empresa também foi borrado. Cada imagem foi conferida: o detector continua
apontando a infração depois do borrão (um quadro em que o borrão apagava a detecção ficou de fora).
