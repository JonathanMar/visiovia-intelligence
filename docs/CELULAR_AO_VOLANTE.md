# Celular ao volante: desenho, sondagem e limitações

**Situação:** implementado e testado (`domain/phone_rules.py`, `infrastructure/detectors/phone_live.py`,
`tests/unit/test_phone.py`). Fica **desligado por padrão** (`LIVE_PHONE=false`) até existir um detector
de celular validado para câmera de via (ver a seção 3).

## 1. Base legal

O CTB, art. 252, parágrafo único (incluído pela Lei 13.281/2016), torna **gravíssima** a conduta de dirigir
**segurando ou manuseando** o telefone celular. No MBFT, o código 763-31 cobre segurar o aparelho e o
763-32 cobre manuseá-lo. Usar o celular sem segurá-lo (inciso VI) continua sendo infração média. Um
celular preso a um suporte no painel não caracteriza "segurar ou manusear", por isso a regra descarta
celulares na faixa de baixo do para-brisa.

## 2. Fluxo (por carro rastreado)

| Etapa | Como | Por quê |
|---|---|---|
| 1. Carro | Detector geral (YOLOv8n COCO) com rastreador, só `car`. | Caminhão e ônibus têm cabine alta e para-brisa fora do padrão. |
| 2. Frente do carro | Entre a observação mais antiga e a mais recente da janela (1 a 3 s), a altura da caixa **cresce** ≥ 12%, ou seja, o carro se aproxima da câmera. Se a caixa encolhe, é traseira; se fica estável, o carro está de lado. Nos dois casos não se verifica. Caixas encostadas na borda do quadro não contam, porque o carro que entra pela borda “cresce” mesmo de traseira. | O motorista só aparece pelo para-brisa, na vista frontal. O movimento dispensa um classificador de orientação. |
| 3. Recorte | Faixa de cima da caixa (0–55% da altura), ampliada para 640 px; carros com menos de 160 px de altura ficam de fora. | O celular é um objeto pequeno; no quadro inteiro ele tem poucos pixels. |
| 4. Detector no recorte | Pessoas (classe 0) e celulares (classe 67) no mesmo passe. | Um modelo só, sem custo extra de carregamento. |
| 5. Lado do motorista | No Brasil o volante fica à esquerda. Visto de frente, o motorista aparece na **metade direita** da imagem do carro (`DRIVER_SEAT`). | Passageiro ao celular não é infração. |
| 6. Celular na mão | O centro do celular precisa estar dentro da caixa do motorista ampliada em 30% e fora dos 15% de baixo do para-brisa. | Exclui o suporte no painel e celulares de outras pessoas. |
| 7. Votação | ≥ 3 observações positivas, que sejam ≥ 30% das verificações do carro; um alerta por carro. | O celular some atrás da mão ou do reflexo; um quadro isolado não decide. |
| 8. Saída | `phone_violation` vai para a fila de validação humana. | É suspeita, não autuação. |

O mesmo fluxo vale para os vídeos gravados e para as câmeras ao vivo. Com a câmera em movimento,
o histórico é zerado, porque o crescimento da caixa deixa de indicar aproximação.

**Custo:** com `LIVE_PHONE` ligado, há uma inferência extra do YOLO (síncrona, no laço) para cada carro
de frente, a cada 4 quadros. Em CPU, isso reduz a taxa de quadros quando há muitos carros vindo ao
mesmo tempo.

## 3. Sondagem: o detector COCO genérico serve?

Script: `scripts/validacao_celular/sondagem.py`. Resultado: `validacao/celular/sondagem.json` (2026-12-10).
A sondagem usa **o mesmo caminho do verificador ao vivo**: recorte do para-brisa, ampliação, detector
no recorte e regra de celular na mão do motorista. Fica de fora só a etapa de vista frontal, porque
são fotos e não vídeo.

| Teste | Resultado |
|---|---|
| **Quadro inteiro**, 600 imagens de para-brisa das bases de cinto (sem celular) | 34 imagens (5,7%) com "celular" ≥ 0,25. Na inspeção, **todas** eram o próprio carro visto de cima, confundido com um celular. |
| **Recorte do para-brisa**, nas mesmas 600 imagens | Ainda aparece alguma caixa de "celular" em 31 recortes, mas o verificador, depois da regra de motorista e mão, **não acusou nenhuma** (0 de 600; IC 95% de Wilson: 0–0,6%). |
| **Acerto em fotos reais com vista externa** (de fora do veículo; 2 carros e 1 moto) | **0 de 3**: o detector não acha o celular nem no quadro inteiro (confiança ≤ 0,005) nem no recorte. |
| **Fotos internas** (câmera dentro do carro; não é o cenário do sistema) | O verificador acusou 2 de 4. São listadas só para mostrar que o detector acha celulares grandes e nítidos. |

Conclusões:

1. **Rodar o detector no quadro inteiro não serve.** Carros vistos de cima viram "celulares".
   O recorte do para-brisa somado à regra do motorista eliminou os falsos alarmes nesta amostra.
2. **O detector COCO genérico não acha o celular na vista que importa**, a externa pelo para-brisa.
   O COCO tem celulares grandes e nítidos em fotos do dia a dia, não um aparelho parcialmente coberto
   pela mão, atrás de um vidro com reflexo. O resultado coincide com o de Carrell e Atapour-Abarghouei
   (2021), que só obtiveram bom desempenho depois de ajustar detectores a uma base própria de câmeras
   de via.
3. As fotos positivas são poucas (7, do Wikimedia Commons) e não representam uma câmera de via. Elas
   servem para mostrar a falha, não para estimar a revocação.

Por isso a verificação fica **desligada** e o painel registra o modelo sem métrica offline.

## 4. Como avançar (trabalho futuro)

1. **Base de teste:** gravar no campus, com câmera fixa elevada de frente para o fluxo, carros com o
   motorista segurando o celular (encenação com consentimento) e sem celular. A meta são pelo menos 30
   casos positivos para o intervalo de confiança ficar útil. Rotular a caixa do celular e o lado do ocupante.
2. **Modelo especialista:** ajustar um YOLO (pessoa, celular) com recortes de para-brisa, como no capacete.
   Plugar com `PHONE_MODEL_PATH` e `PHONE_CLASS_IDS`, sem mudar o fluxo.
3. **Validar** como os outros modelos: teste sem vazamento, IC por bootstrap e conferência humana em
   campo. Só depois ligar `LIVE_PHONE`.
4. **Motocicletas:** o celular junto do capacete é mais visível que dentro do carro, mas o
   enquadramento (art. 252 e 244) e o recorte são outros; fica fora deste módulo.

## 5. Configuração

| Variável | Padrão | Efeito |
|---|---|---|
| `LIVE_PHONE` | `false` | Liga a verificação nos vídeos e câmeras. |
| `PHONE_MODEL_PATH` | vazio | Vazio usa o YOLOv8n COCO; um caminho usa um modelo especialista. |
| `PHONE_CLASS_IDS` | `(0, 67)` | Índices de (pessoa, celular) na saída do modelo. |
| `PHONE_CONF` | `0.25` | Confiança mínima das caixas. |
| `LIVE_PHONE_MIN_BOX_PX` | `160` | Altura mínima do carro, em pixels, para avaliar. |

## Referências

- BRASIL. Lei nº 9.503, de 23 de setembro de 1997 (Código de Trânsito Brasileiro), art. 252, parágrafo
  único, incluído pela Lei nº 13.281/2016.
- CARRELL, S.; ATAPOUR-ABARGHOUEI, A. Identification of driver phone usage violations via state-of-the-art
  object detection with tracking. arXiv:2109.02119, 2021.
