## O que muda

<!-- Resumo em 1–3 frases. Feche a issue relacionada com "Closes #123". -->

## Como testar

<!-- Passos para conferir a mudança (comando, tela do painel, imagem de exemplo). -->

## Checklist

- [ ] `python -m pytest` passa localmente; teste novo para o comportamento novo
- [ ] Documentação atualizada (README, `docs/`, `.env.example`) se mudou configuração, API ou comportamento
- [ ] Sem segredos, pesos de modelo (`.onnx`, `.pt`) ou imagens de pessoas não borradas no diff
- [ ] Prints anexados se mexeu no painel
- [ ] Resultados numéricos vêm de inferência real fora do treino (não de mocks)
