# Trabalho de Conclusão de Curso

Materiais do TCC que deu origem ao VisioVia Intelligence, defendido em 14/12/2026 no Bacharelado em Ciência da
Computação do IFSULDEMINAS, Campus Muzambinho. Autor: Jonathan de Oliveira Marcon. Orientador: Prof. Dr. Paulo
César dos Santos.

## Documentos

| Arquivo | Conteúdo |
|---|---|
| [Monografia_VisioVia.pdf](Monografia_VisioVia.pdf) | Monografia (versão 12, de 14/12/2026) |
| [Monografia_VisioVia.docx](Monografia_VisioVia.docx) | A mesma monografia, editável |
| [Apresentacao_Banca.pdf](Apresentacao_Banca.pdf) | Slides da defesa, com as notas de fala no `.pptx` |
| [Apresentacao_Banca.pptx](Apresentacao_Banca.pptx) | Slides editáveis |
| [Roteiro_Apresentacao.pdf](Roteiro_Apresentacao.pdf) | Roteiro da fala, slide a slide |

Nos slides, a linha com o usuário e a senha da conta da banca foi trocada por um aviso; o resto está como na
defesa. A demonstração online citada nos slides era temporária. Para ver o sistema, instale-o
([INSTALACAO.md](../INSTALACAO.md)) ou veja as [telas no README](../../README.md#como-é).

Para trocar a monografia por uma versão nova, substitua os dois arquivos mantendo os nomes, atualize a versão na
tabela acima e registre a mudança no [CHANGELOG](../../CHANGELOG.md).

## Dados da pesquisa

Tudo o que sustenta os números da monografia, sem imagens de pessoas nem dados que identifiquem participantes.

| Pasta ou arquivo | Conteúdo | Como gerar de novo |
|---|---|---|
| [validacao/campo/](../../validacao/campo/) | Conferência humana das detecções nas cenas encenadas: 614 detecções (capacete 94 de 97; detector geral 511 de 513) | `scripts/exportar_validacao_campo.py` |
| [validacao/campo/locais_campus.json](../../validacao/campo/locais_campus.json) e [zonas.json](../../validacao/campo/zonas.json) | Locais do campus onde cada vídeo foi gravado (mapa 3D) e parâmetros das regras por câmera, como estavam na produção | cópia do que a plataforma grava em `validacao/` |
| [validacao/modelos/](../../validacao/modelos/) | Teste dos modelos em fotos inéditas (capacete 181, cinto 47), pares e sensibilidade | `scripts/validacao_modelos/` |
| [validacao/ablacao/](../../validacao/ablacao/) | Ablação dos filtros (votação, tamanho mínimo, rastreamento) | `scripts/ablation_eventos.py` |
| [validacao/celular/](../../validacao/celular/) | Sondagem do detector de celular ao volante | `scripts/validacao_celular/` |
| [validacao/fotos/](../../validacao/fotos/) | Detecções nas fotos do campus (falsos positivos) | — |
| [validacao/questionario/](../../validacao/questionario/) | Questionário de percepção, resultados agregados (n = 29) | `scripts/analisar_questionario.py` |
| [questionario/](../questionario/) | Instrumento, termo de consentimento e script do formulário | — |

O que **não** é publicado, e por quê:

- **Respostas individuais do questionário**, inclusive o texto das questões abertas. O termo de consentimento prevê
  divulgação só agregada.
- **Vídeos e fotos brutos do campus.** Mostram pessoas sem borrar. As cenas foram encenadas, mas o direito de imagem
  continua valendo. As imagens de exemplo do repositório têm rostos e placas borrados.
- **Conjuntos de treino.** Vêm de bases públicas com licenças próprias. As fontes estão nos repositórios de treino.

## Treino dos modelos

O código de treino, os conjuntos usados e os testes de cada modelo ficam em repositórios próprios. Os pesos
exportados para ONNX estão na [release v1.0.0](https://github.com/JonathanMar/visiovia-intelligence/releases/tag/v1.0.0)
deste repositório, com o SHA-256 de cada arquivo.

| Modelo | Repositório de treino | Pesos |
|---|---|---|
| Capacete (YOLO11s) | [JonathanMar/helmet-detect](https://github.com/JonathanMar/helmet-detect) | [v1.0.0](https://github.com/JonathanMar/helmet-detect/releases/tag/v1.0.0) |
| Cinto (YOLOv8n) | [JonathanMar/seatbelt-training](https://github.com/JonathanMar/seatbelt-training) | [v1.0.0](https://github.com/JonathanMar/seatbelt-training/releases/tag/v1.0.0) |
| Veículos, motos e pessoas (YOLOv8n COCO) | pesos oficiais da Ultralytics, sem novo treino | release deste repositório |
| Celular ao volante (YOLO11s COCO, 1280 px) | pesos oficiais da Ultralytics, sem novo treino | release deste repositório |

Métricas, limitações e licenças de cada modelo: [MODEL_CARD.md](../MODEL_CARD.md).

## Como citar

Use o botão **"Cite this repository"** do GitHub ou o [CITATION.cff](../../CITATION.cff). A citação preferida é a da
monografia.
