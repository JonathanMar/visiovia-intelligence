# Questionário de percepção da comunidade acadêmica — instrumento, livro de códigos e plano de análise

VisioVia Intelligence · TCC · IFSULDEMINAS – Campus Muzambinho · Instrumento **v3 (2026-12-08)**

Este documento acompanha o formulário criado por `criar_formulario.gs`. Ele registra **o que se pergunta, por
quê, como as respostas são codificadas e como serão analisadas**. O plano de análise foi fixado **antes** da
coleta, para que a análise não seja escolhida depois de ver os dados.

## 1. Objetivos do questionário (objetivo específico "i" da monografia)

| Objetivo | Perguntas |
|---|---|
| O1. Caracterizar quem respondeu (para saber a quem os resultados se aplicam) | 1–4 |
| O2. Medir a percepção de frequência das condutas de risco que a plataforma detecta ou pode vir a detectar | 5–10 |
| O3. Medir a sensação de segurança, separando quem anda a pé de quem usa veículo | 11–12 |
| O4. Apontar locais percebidos como perigosos (para escolher onde instalar câmera fixa) | 13 |
| O5. Avaliar a utilidade percebida dos indicadores e a aceitação, incluindo a preocupação com privacidade | 14–19 |
| O6. Priorizar indicadores e ações (liga o sistema às "ações preventivas e educativas" do problema de pesquisa) | 20–21 |
| O7. Captar temas não previstos | 22 |

**O que o questionário não mede**: a frequência real das infrações (isso é papel da plataforma e da contagem
manual). Percepção e medição são comparadas na discussão, mas não se substituem.

## 2. Boas práticas aplicadas e mudanças em relação à versão do Apêndice A (v1)

| # | Boa prática | Como foi aplicada | Mudança em relação à v1 |
|---|---|---|---|
| 1 | Consentimento explícito e verificável | Termo de Consentimento (TCLE) em 11 itens numa seção própria e **caixa de consentimento** com 4 declarações obrigatórias (validação "marcar exatamente 4"); quem não concorda fecha a página e nada é registrado | v1 tratava "continuar" como consentimento |
| 2 | Elegibilidade explícita | Declaração "Tenho 18 anos ou mais" na caixa de consentimento. O campus tem estudantes de cursos técnicos integrados, muitos menores de idade | v1 só declarava no texto |
| 2b | Transparência sobre o uso de IA | Item 7 do termo e declaração própria na caixa: respostas anônimas analisadas com apoio de modelos de linguagem, anonimização prévia dos campos abertos, sem identificação, sem decisões sobre pessoas, sem treino de modelos, revisão humana de todo resultado e declaração do uso no TCC | — |
| 3 | Informação completa antes de consentir | Objetivo, tempo, voluntariedade, direito de desistir, impossibilidade de retirar após o envio (anônimo), riscos, benefícios, uso e descarte dos dados, contato | v1 não tinha riscos, descarte, contato nem limite de retirada |
| 4 | Anonimato real | Sem e-mail, sem login, sem nome; resumo de respostas oculto; categorias de perfil amplas; campos abertos com aviso para não escrever nomes ou placas; grupos com n < 5 não são apresentados | Faixa etária e dias de circulação acrescentados, sempre em faixas largas |
| 5 | Evitar indução (*priming*) | Percepção de segurança e frequências (5–13) vêm **antes** da descrição da plataforma (seção 3) | v1 descrevia a plataforma logo na abertura, antes de perguntar sobre segurança |
| 6 | Descrição neutra do sistema | Diz o que faz, o que não faz (identificar, multar) e que pode errar | v1 só listava vantagens |
| 7 | Um conceito por item (sem perguntas "duplas") | v1 q4 ("contramão **ou** velocidade") virou 7 e 8; v1 q7 ("ações educativas **e** sinalização") virou 15 e 16 | — |
| 8 | Período de referência explícito | "Nos últimos 30 dias", que reduz o viés de memória | v1 não tinha período |
| 9 | Opção de fuga legítima | "Não sei / não observei" nas frequências; "Não se aplica a mim" nos itens 11–12 | v1 forçava resposta |
| 10 | Escalas totalmente rotuladas | Todos os 5 pontos com rótulo verbal (não só os extremos), em botões, o que funciona bem no celular | v1 usava escala 1–5 com âncoras só nas pontas |
| 11 | Segurança por modo de circulação | Item para pedestre (11) e para veículo (12) | v1 tinha um item só |
| 12 | Itens de controle de aquiescência | 18 (preocupação com privacidade) vai na direção contrária a 17 (apoio); a análise cruza os dois | mantido e explicitado |
| 13 | Cobertura das condutas da plataforma e das extensões | Cinto (6), estacionamento irregular (9) e quase acidentes (10) | acrescentados |
| 14 | Limite de escolhas | 20: até 3; 21: até 2 (validação do Forms), o que força priorizar | v1 sem limite |
| 15 | Carga baixa | 23 perguntas (2 abertas opcionais), 4 a 5 minutos, barra de progresso | — |
| 16 | Versão do instrumento | "v3 (2026-12-08)" no rodapé da descrição; o arquivo `.gs` fica versionado no Git | — |
| 17 | Teste opcional da plataforma (v3) | Link de demonstração **só na Parte 3**, depois das perguntas de percepção (5–13), para não induzi-las; marcado como opcional. A conta de demonstração vê só câmeras públicas e imagens de exemplo de datasets abertos; fotos enviadas não são guardadas e os vídeos do campus não aparecem. O item 23 registra quem testou. A Parte 3 mostra prints das telas do acesso de teste para quem não abrir o link | v2 só descrevia a plataforma |

## 3. Instrumento (texto para o Apêndice A da monografia)

**Apresentação.** Texto integral em `criar_formulario.gs` (`form.setDescription`): objetivo, duração, participação
voluntária e anônima, direito de desistir antes do envio, impossibilidade de retirar respostas anônimas depois
do envio, risco mínimo, ausência de benefício direto, uso agregado (grupos com n ≥ 5), exclusão após a defesa,
enquadramento na Resolução CNS nº 510/2016 (art. 1º, parágrafo único, I) e contatos.

**Termo de Consentimento Livre e Esclarecido** (seção própria, 11 itens): 1. sobre a pesquisa; 2. objetivo; 3. quem pode participar; 4. o que você vai fazer; 5. participação voluntária; 6. anonimato (LGPD, art. 12); 7. tratamento dos dados com inteligência artificial; 8. riscos e benefícios; 9. uso, guarda e descarte; 10. aspectos éticos (CNS 510/2016); 11. contato. Texto integral em `criar_formulario.gs`.

**Caixa de consentimento** (obrigatório marcar as 4):
- Tenho 18 anos ou mais.
- Li e entendi este Termo de Consentimento.
- Estou ciente de que as respostas anônimas serão analisadas com apoio de inteligência artificial, conforme o item 7.
- Concordo, de forma livre e voluntária, em participar desta pesquisa.

**Parte 1 — Perfil**
1. Qual é o seu principal vínculo com o campus? (Estudante de curso técnico; Estudante de graduação; Estudante de pós-graduação; Servidor(a) docente; Servidor(a) técnico-administrativo(a); Trabalhador(a) terceirizado(a); Outro)
2. Qual é a sua faixa etária? (18–24; 25–34; 35–49; 50 ou mais)
3. Em média, em quantos dias por semana você circula pelas vias internas do campus? (1 ou menos; 2–3; 4–5; 6–7)
4. Como você circula com mais frequência pelas vias internas? (A pé; Bicicleta; Motocicleta; Carro; Ônibus ou transporte escolar; Outro)

**Parte 2 — O que você observa** (últimos 30 dias; Nunca / Raramente / Às vezes / Frequentemente / Sempre / Não sei ou não observei)

5. motociclistas ou garupas sem capacete
6. ocupantes de carros sem cinto de segurança
7. veículos na contramão
8. veículos em velocidade inadequada para o local
9. veículos estacionados ou parados atrapalhando pedestres ou outros veículos
10. situações de quase atropelamento ou quase colisão (vividas ou presenciadas)

Concordância (Discordo totalmente … Concordo totalmente; Não se aplica a mim):

11. Sinto-me seguro(a) ao circular a pé pelas vias internas do campus.
12. Sinto-me seguro(a) ao circular de veículo (carro, moto ou bicicleta) pelas vias internas do campus.
13. Qual local das vias internas você considera mais perigoso? (aberta, opcional)

**Parte 3 — Sobre a plataforma** (descrição neutra; lista do que há de novo — link de teste, criação de conta de visitante, teste com imagens ou foto, câmeras públicas ao vivo com PARE, proibido seguir em frente e faixa, alertas de animal em vídeo, mapa 3D do campus para a equipe; 7 prints das telas do acesso de teste em `docs/questionario/telas/`, com placas borradas)

Concordância (Discordo totalmente … Concordo totalmente):

14. Indicadores de fluxo (horários de maior movimento, pontos de travessia mais usados) seriam úteis para a gestão do campus.
15. Indicadores de condutas de risco ajudariam a planejar ações educativas.
16. Indicadores de condutas de risco ajudariam a planejar melhorias na sinalização e nas vias.
17. Eu apoiaria o uso de um sistema como este no campus, desde que não identificasse pessoas nem placas.
18. Tenho preocupação com a privacidade em um sistema de monitoramento por câmeras, mesmo sem identificação de pessoas.
19. Saber que as vias são monitoradas, mesmo sem identificação, me faria circular com mais cuidado.
20. Quais informações seriam mais úteis? (até 3: horários de maior movimento; pontos de travessia; motociclistas sem capacete; contramão; velocidade inadequada; estacionamento irregular; evolução ao longo do semestre; nenhuma dessas)
21. Quais ações você considera mais adequadas? (até 2: campanhas educativas; sinalização; redutores de velocidade; orientação presencial; painel eletrônico com mensagens; nenhuma ação é necessária)

**Parte 4 — Comentários**

22. Sugestões ou comentários (aberta, opcional).
23. Você testou a plataforma pelo link de teste da Parte 3? (Sim, antes de responder a Parte 3; Sim, mas só depois de responder a Parte 3; Não)

## 4. Livro de códigos

| Item | Tipo | Codificação |
|---|---|---|
| Consentimento | caixa de seleção | o Forms só aceita o envio com as 4 caixas marcadas; o script descarta qualquer linha sem as 4 |
| 1–4 | nominal / ordinal | rótulo original; 2 e 3 são ordinais na ordem listada |
| 5–10 | ordinal | Nunca = 1, Raramente = 2, Às vezes = 3, Frequentemente = 4, Sempre = 5; "Não sei / não observei" = ausente (excluído do denominador e reportado à parte) |
| 11–12 | ordinal | Discordo totalmente = 1 … Concordo totalmente = 5; "Não se aplica a mim" = ausente (reportado à parte) |
| 14–19 | ordinal | 1–5 como acima. **18 não é invertido nem somado** a outros itens: é analisado sozinho |
| 13, 22 | texto | análise temática (seção 5.4) |
| 23 | nominal | "Sim, antes" = testou antes da Parte 3; as outras duas = não testou antes. Ausente nas respostas da v2 |
| 20, 21 | múltipla resposta | uma variável binária por opção (0/1); "nenhuma" marcada junto de outra opção é tratada como inconsistência e reportada |

## 5. Plano de análise (definido antes da coleta)

1. **Descrição da amostra**: n válido, período de coleta, distribuição por vínculo, faixa etária e modo de
   circulação. Sempre que possível, comparar com o total de pessoas de cada vínculo no campus (dado da
   secretaria) para mostrar a cobertura. A amostra é **não probabilística**: os resultados descrevem quem
   respondeu, não toda a comunidade.
2. **Itens ordinais (5–12, 14–19)**: frequências e percentuais por categoria, **mediana e intervalo
   interquartil**, e percentual de "concordam" (4 + 5) e "discordam" (1 + 2), com **IC 95% de Wilson** para o
   percentual de concordância (mesmo método da validação dos modelos). **Não se calcula média** de escala
   Likert: os dados são ordinais.
3. **Comparações planejadas** (poucas, para não multiplicar testes):
   - H-a: a sensação de segurança a pé (11) difere entre quem circula principalmente a pé e quem usa veículo
     (4). Teste de Mann-Whitney, com tamanho de efeito *r*.
   - H-b: apoio (17) × preocupação com privacidade (18). Tabela cruzada e correlação de Spearman; espera-se
     correlação negativa fraca a moderada. Uma correlação positiva forte sugere aquiescência (concordar com
     tudo).
   - H-c (exploratória, v3): os itens 14–17 e 19 diferem entre quem testou a plataforma antes da Parte 3 e
     quem não testou (23). Mann-Whitney com *r*, sem correção, reportada como exploratória: quem escolhe
     testar já pode ter uma opinião diferente (autosseleção), então não se conclui causa.
   - Se n por grupo < 10, apresentar só a descrição, sem teste.
4. **Questões abertas (13, 22)**: análise temática (BRAUN; CLARKE, 2006), com códigos atribuídos a cada
   resposta e contagem por tema. Se possível, um segundo codificador revisa 20% das respostas, e se reporta o
   percentual de concordância. Locais citados em 13 são agrupados e cruzados com os locais onde a plataforma
   foi testada.
5. **Múltipla escolha (20, 21)**: percentual de respondentes que marcou cada opção (a soma passa de 100%), com
   IC de Wilson.
6. **Triangulação**: comparar a percepção de frequência (5 e 7) com o que a plataforma mediu nos vídeos
   (capacete: 24 infrações confirmadas; contramão). Percepção alta × medição baixa, ou o contrário, vira
   ponto de discussão, não "validação" de um pelo outro.
7. **Uso de IA na análise (procedimento)**: (a) baixar o CSV; (b) revisar manualmente as respostas abertas e apagar nomes, placas ou detalhes identificáveis; (c) só então usar o modelo de linguagem, com a instrução registrada (prompt salvo junto dos resultados), para sugerir códigos temáticos e conferir as tabelas; (d) o pesquisador revisa cada código sugerido e recalcula as estatísticas com `scripts/analisar_questionario.py`, que é determinístico; (e) a monografia declara a ferramenta, a versão, a data e o papel da IA. As estatísticas nunca vêm só da IA.
8. **Anonimato na divulgação**: nenhuma tabela cruzada com célula < 5. Grupos pequenos (ex.: terceirizados)
   são agregados em "outros vínculos".

Script: `scripts/analisar_questionario.py` (lê o CSV baixado da planilha de respostas e gera a Tabela 9 e as
demais tabelas em Markdown e CSV).

## 6. Procedimento de aplicação

1. **Piloto** (antes de divulgar): 5 a 8 pessoas de vínculos diferentes respondem e, em seguida, dizem em voz
   alta o que entenderam de cada pergunta (entrevista cognitiva curta). Medir o tempo. Ajustar redação
   ambígua. **Apagar as respostas do piloto** da planilha antes da coleta e registrar a versão final.
2. **Divulgação**: e-mail institucional e grupos dos cursos, com o mesmo texto para todos os grupos (evita
   viés de convite). Registrar canais e datas.
3. **Período**: 10 a 14 dias, com **um** lembrete na metade do período. Encerrar no Forms ("Não aceitar
   respostas") na data prevista.
4. **Taxa de resposta**: reportar n / população estimada de cada vínculo.
5. **Exportação**: baixar o CSV ao final, salvar com hash SHA-256 e data, e apagar as respostas brutas após a
   entrega final, como prometido no termo.

## 7. Texto sugerido para a Seção 4.6 da monografia (substitui o parágrafo do questionário)

> O questionário foi elaborado no Google Formulários e aplicado à comunidade acadêmica do campus (estudantes,
> servidores e trabalhadores terceirizados) maiores de 18 anos. Antes das perguntas, o formulário informa o
> objetivo da pesquisa, a duração estimada, o caráter voluntário e anônimo da participação, o direito de
> desistir antes do envio, os riscos e benefícios, a forma de uso e de descarte dos dados e os contatos do
> pesquisador e do orientador, além de informar que as respostas anônimas são analisadas com apoio de
> ferramentas de inteligência artificial, após a remoção de qualquer dado identificável dos campos abertos e
> com revisão do pesquisador; a participação depende da marcação de quatro declarações obrigatórias
> (maioridade, leitura do termo, ciência do uso de inteligência artificial e concordância em participar). Não são coletados nome, e-mail ou outro dado que
> permita identificar o respondente, e as categorias de perfil são amplas. Para evitar que a descrição da
> plataforma influenciasse a percepção de segurança, as perguntas sobre as condutas observadas nos últimos
> 30 dias e sobre a sensação de segurança precedem a apresentação da plataforma, que é descrita de forma
> neutra, inclusive quanto às suas limitações. O instrumento (Apêndice A) tem 23 perguntas: quatro de perfil,
> seis de frequência, oito afirmações em escala Likert de cinco pontos totalmente rotulada, duas de múltipla
> escolha com limite de opções, duas abertas opcionais e uma que registra se a pessoa testou a plataforma por
> um link de demonstração oferecido, de forma opcional, junto da descrição do sistema. O instrumento foi testado em piloto com [n] pessoas
> antes da divulgação. As respostas fechadas são analisadas por frequências, percentuais, mediana e intervalo
> interquartil, com intervalo de confiança de Wilson para o percentual de concordância; as comparações entre
> grupos usam o teste de Mann-Whitney e a correlação de Spearman, definidos antes da coleta; as respostas
> abertas são submetidas a análise temática (BRAUN; CLARKE, 2006). Nenhum resultado é apresentado para grupos
> com menos de cinco respondentes.

Referência a acrescentar:

BRAUN, Virginia; CLARKE, Victoria. Using thematic analysis in psychology. **Qualitative Research in
Psychology**, [s. l.], v. 3, n. 2, p. 77-101, 2006. DOI: https://doi.org/10.1191/1478088706qp063oa.

## 8. Modelo da nova Tabela 9

| Afirmação | n | Concordam % (IC 95%) | Neutros % | Discordam % | Mediana (IIQ) |
|---|---|---|---|---|---|
| 11. Seguro(a) a pé | | | | | |
| 12. Seguro(a) de veículo | | | | | |
| 14. Indicadores de fluxo úteis | | | | | |
| 15. Indicadores de risco → ações educativas | | | | | |
| 16. Indicadores de risco → sinalização | | | | | |
| 17. Apoiaria sem identificação | | | | | |
| 18. Preocupação com privacidade | | | | | |
| 19. Circularia com mais cuidado | | | | | |

Fonte: elaborado pelo autor. Concordam: 4 e 5; discordam: 1 e 2. "Não se aplica" excluído do n.
