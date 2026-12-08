/**
 * VisioVia Intelligence — Questionário de percepção da comunidade acadêmica (TCC)
 * IFSULDEMINAS – Campus Muzambinho · Bacharelado em Ciência da Computação
 *
 * COMO USAR
 * 1. Acesse https://script.google.com com a conta dona da pasta do TCC e crie um projeto.
 * 2. Cole este arquivo inteiro no editor, salve e execute a função `criarFormulario`.
 * 3. Autorize o acesso ao Formulários, Planilhas e Drive quando o Google pedir.
 * 4. Os links (edição, resposta e planilha) aparecem em "Execuções" > registro.
 *
 * O script cria o formulário e a planilha de respostas dentro de PASTA_ID.
 * Rodar de novo cria uma cópia nova: apague a anterior se não quiser duplicatas.
 *
 * Antes de divulgar: preencha CONTATO_PESQUISADOR, rode o piloto (ver
 * docs/questionario/INSTRUMENTO_QUESTIONARIO.md, seção 6).
 *
 * PRINTS DAS TELAS (Parte 3): o script procura a subpasta PASTA_TELAS dentro de PASTA_ID e insere
 * as imagens listadas em TELAS. Os arquivos estão em docs/questionario/telas/ no repositório; se
 * algum faltar no Drive, ele é só pulado (aparece um aviso no registro de execução).
 */

// Pasta "Jonathan Marcon - TCC/QUESTIONARIO" no Drive.
const PASTA_ID = '1w2uYTp-f75olA2aBHXkwbOnOqr8EVBz-';

// Subpasta de PASTA_ID com os prints das telas (Drive: 07_QUESTIONARIO/telas).
const PASTA_TELAS = 'telas';
// [arquivo, título, legenda]. Imagens de exemplo vêm de datasets abertos (CC BY 4.0), placas borradas.
const TELAS = [
  ['1-login.jpg', 'Tela de entrada',
   'Quem não tem conta pode tocar em "Só quero testar (entrar sem conta)" ou criar uma conta de visitante.'],
  ['2-teste-capacete.jpg', 'Teste com imagem: motociclista sem capacete',
   'Ao escolher uma imagem, o sistema marca em vermelho a infração encontrada e resume o que detectou.'],
  ['3-teste-cinto.jpg', 'Teste com imagem: motorista sem cinto',
   'A mesma análise para cinto de segurança, vista pelo para-brisa. A placa do veículo está borrada.'],
  ['6-moto-3-pessoas.jpg', 'Teste com imagem: moto com 3 ou mais pessoas',
   'Numa foto, o sistema também aponta motos levando mais de um passageiro.'],
  ['4-camera-ao-vivo.jpg', 'Câmera pública de trânsito ao vivo',
   'Detecção em tempo real: os veículos são contados ao cruzar a linha azul; as faixas de pedestres aparecem ' +
   'em branco e a regra de "proibido seguir em frente", em vermelho.'],
  ['7-camera-pare.jpg', 'Câmera pública ao vivo: PARE',
   'Na rotatória de Itaocara (RJ), a linha vermelha marca o PARE pintado na pista: quem passa por ela subindo ' +
   'sem ter parado é marcado como infração.'],
  ['5-celular.jpg', 'A área de teste no celular',
   'Funciona no celular: dá para enviar uma foto da galeria ou tirar uma na hora.'],
];

// Preencha com o e-mail institucional do pesquisador antes de publicar.
const CONTATO_PESQUISADOR = '[e-mail institucional do pesquisador]';
const CONTATO_ORIENTADOR = 'Prof. Dr. Paulo César dos Santos (orientador)';

const VERSAO = 'v3 (2026-12-08)';

// Link de teste da plataforma: entra sem login numa conta de demonstração que só vê câmeras
// públicas e imagens de exemplo (nada enviado é guardado; os vídeos do campus não aparecem).
const LINK_TESTE = 'https://visiovia-intelligence.vercel.app/demo';

// Escalas totalmente rotuladas (boa prática: todos os pontos com rótulo verbal).
const FREQ = ['Nunca', 'Raramente', 'Às vezes', 'Frequentemente', 'Sempre', 'Não sei / não observei'];
const LIKERT = ['Discordo totalmente', 'Discordo', 'Nem concordo nem discordo', 'Concordo', 'Concordo totalmente'];
const LIKERT_NA = LIKERT.concat(['Não se aplica a mim']);

function criarFormulario() {
  const form = FormApp.create('Segurança nas vias internas do campus — pesquisa de percepção (TCC)');

  // ---------- Configurações de anonimato e qualidade ----------
  form.setCollectEmail(false);            // nenhum e-mail coletado
  try { form.setRequireLogin(false); } catch (e) { /* só existe em contas Workspace */ }
  form.setLimitOneResponsePerUser(false); // limitar exigiria login, o que quebra o anonimato
  form.setAllowResponseEdits(false);
  form.setPublishingSummary(false);       // respondentes não veem as respostas dos outros
  form.setShowLinkToRespondAgain(false);
  form.setProgressBar(true);
  form.setShuffleQuestions(false);        // a ordem é intencional (percepção antes da plataforma)
  form.setConfirmationMessage(
    'Obrigado pela participação! Suas respostas foram registradas de forma anônima. ' +
    'Os resultados serão divulgados apenas de forma agregada no Trabalho de Conclusão de Curso. ' +
    'Quer conhecer a plataforma? Acesse ' + LINK_TESTE + ' (sem login). ' +
    'Dúvidas: ' + CONTATO_PESQUISADOR + '.');

  form.setDescription(
    'Pesquisa do Trabalho de Conclusão de Curso de Ciência da Computação do IFSULDEMINAS – ' +
    'Campus Muzambinho sobre a segurança nas vias internas do campus.\n\n' +
    'Leva de 4 a 5 minutos. É voluntária e anônima: não pedimos nome, e-mail, matrícula ou ' +
    'qualquer dado que identifique você.\n\n' +
    'Na próxima tela está o Termo de Consentimento. Leia com atenção antes de participar.');

  // ---------- Seção 1: Termo de Consentimento Livre e Esclarecido ----------
  form.addPageBreakItem()
    .setTitle('Termo de Consentimento Livre e Esclarecido')
    .setHelpText('Leia todos os itens. Para participar, marque as caixas no final desta página.');

  const termo = [
    ['1. Sobre a pesquisa',
     'Esta pesquisa integra o Trabalho de Conclusão de Curso "Desenvolvimento de uma plataforma ' +
     'inteligente baseada em Deep Learning e Visão Computacional para o monitoramento automatizado da ' +
     'circulação de veículos e pedestres e apoio à segurança viária em ambiente institucional", do curso ' +
     'de Bacharelado em Ciência da Computação do IFSULDEMINAS – Campus Muzambinho. Pesquisador: Jonathan ' +
     'de Oliveira Marcon. Orientador: Prof. Dr. Paulo César dos Santos.'],
    ['2. Objetivo',
     'Conhecer como a comunidade acadêmica percebe a segurança nas vias internas do campus e a utilidade ' +
     'de indicadores produzidos por um sistema de análise de imagens.'],
    ['3. Quem pode participar',
     'Estudantes, servidores, trabalhadores terceirizados e demais pessoas que circulam pelo campus, ' +
     'com 18 anos ou mais.'],
    ['4. O que você vai fazer',
     'Responder 23 perguntas: 21 de múltipla escolha e 2 abertas opcionais. Leva de 4 a 5 minutos. ' +
     'Você pode pular as perguntas opcionais. Se quiser, também pode testar a plataforma por um link ' +
     'na Parte 3; o teste é opcional e não registra quem acessou.'],
    ['5. Participação voluntária',
     'Você não é obrigado(a) a participar e pode desistir a qualquer momento antes de enviar, basta fechar ' +
     'a página, sem nenhum prejuízo na sua relação com a instituição. Nada é registrado antes do envio. ' +
     'Como as respostas são anônimas, depois do envio não é possível localizá-las para excluí-las.'],
    ['6. Anonimato',
     'O formulário não coleta nome, e-mail, matrícula ou conta Google, e o pesquisador não tem acesso ao ' +
     'seu endereço IP. As perguntas de perfil usam categorias amplas. Nos campos abertos, não escreva ' +
     'nomes, placas ou outros dados que permitam identificar alguém. Respostas anônimas não são dados ' +
     'pessoais nos termos da Lei nº 13.709/2018 (LGPD), art. 12.'],
    ['7. Tratamento dos dados com inteligência artificial',
     'As respostas anônimas serão organizadas e analisadas com apoio de ferramentas de inteligência ' +
     'artificial (modelos de linguagem), que auxiliam no cálculo das estatísticas e no agrupamento por ' +
     'temas das respostas abertas. Antes de qualquer envio a essas ferramentas, o pesquisador revisa as ' +
     'respostas abertas e remove nomes, placas ou qualquer informação que possa identificar alguém. A IA ' +
     'não é usada para identificar participantes nem para tomar decisões sobre pessoas, e o pesquisador ' +
     'não usa as respostas para treinar modelos de IA. Todo resultado produzido com apoio de IA é ' +
     'conferido pelo pesquisador antes de ser publicado, e o uso dessas ferramentas é declarado no trabalho.'],
    ['8. Riscos e benefícios',
     'O risco é mínimo, limitado a eventual desconforto ao refletir sobre o tema ou ao tempo gasto. Não ' +
     'há benefício direto ou pagamento. Os resultados podem apoiar ações educativas e de sinalização no ' +
     'campus.'],
    ['9. Uso, guarda e descarte',
     'As respostas ficam armazenadas na conta Google do pesquisador, com acesso restrito a ele e ao ' +
     'orientador. Os resultados são divulgados apenas de forma agregada, no TCC e em eventuais artigos, ' +
     'sem apresentar grupos com menos de 5 pessoas. A planilha de respostas será excluída após a defesa ' +
     'e a entrega da versão final do trabalho.'],
    ['10. Aspectos éticos',
     'Pesquisa de opinião com participantes não identificados, conforme a Resolução CNS nº 510/2016, ' +
     'art. 1º, parágrafo único, inciso I. Os princípios de voluntariedade, informação prévia, anonimato ' +
     'e divulgação agregada da resolução são seguidos.'],
    ['11. Contato',
     'Dúvidas antes ou depois de responder: Jonathan de Oliveira Marcon — ' + CONTATO_PESQUISADOR +
     ' · ' + CONTATO_ORIENTADOR + '. Você pode salvar ou imprimir esta página para guardar uma cópia ' +
     'deste termo. Instrumento ' + VERSAO + '.'],
  ];
  termo.forEach(function (t) {
    form.addSectionHeaderItem().setTitle(t[0]).setHelpText(t[1]);
  });

  const DECLARACOES = [
    'Tenho 18 anos ou mais.',
    'Li e entendi este Termo de Consentimento.',
    'Estou ciente de que as respostas anônimas serão analisadas com apoio de inteligência artificial, conforme o item 7.',
    'Concordo, de forma livre e voluntária, em participar desta pesquisa.',
  ];
  form.addCheckboxItem()
    .setTitle('Consentimento')
    .setHelpText('Marque TODAS as caixas para continuar. Se não concordar com algum item, basta fechar ' +
      'esta página: nenhuma resposta será registrada.')
    .setChoiceValues(DECLARACOES)
    .setRequired(true)
    .setValidation(FormApp.createCheckboxValidation()
      .setHelpText('Para participar é preciso marcar todas as caixas.')
      .requireSelectExactly(DECLARACOES.length)
      .build());

  // ---------- Seção 2: perfil ----------
  form.addPageBreakItem()
    .setTitle('Parte 1 de 4 — Perfil')
    .setHelpText('As categorias são amplas de propósito, para que ninguém possa ser identificado.');

  form.addMultipleChoiceItem()
    .setTitle('1. Qual é o seu principal vínculo com o campus?')
    .setChoiceValues([
      'Estudante de curso técnico (integrado ou subsequente)',
      'Estudante de graduação',
      'Estudante de pós-graduação',
      'Servidor(a) docente',
      'Servidor(a) técnico-administrativo(a)',
      'Trabalhador(a) terceirizado(a)',
      'Outro (visitante, prestador de serviço etc.)',
    ])
    .setRequired(true);

  form.addMultipleChoiceItem()
    .setTitle('2. Qual é a sua faixa etária?')
    .setChoiceValues(['18 a 24 anos', '25 a 34 anos', '35 a 49 anos', '50 anos ou mais'])
    .setRequired(true);

  form.addMultipleChoiceItem()
    .setTitle('3. Em média, em quantos dias por semana você circula pelas vias internas do campus?')
    .setChoiceValues(['1 dia ou menos', '2 a 3 dias', '4 a 5 dias', '6 a 7 dias'])
    .setRequired(true);

  form.addMultipleChoiceItem()
    .setTitle('4. Como você circula com mais frequência pelas vias internas do campus?')
    .setChoiceValues([
      'A pé',
      'Bicicleta',
      'Motocicleta (como condutor(a) ou garupa)',
      'Carro (como condutor(a) ou passageiro(a))',
      'Ônibus ou transporte escolar',
    ])
    .showOtherOption(true)
    .setRequired(true);

  // ---------- Seção 3: percepção (antes de apresentar a plataforma, para evitar indução) ----------
  form.addPageBreakItem()
    .setTitle('Parte 2 de 4 — O que você observa nas vias internas')
    .setHelpText('Pense apenas nos ÚLTIMOS 30 DIAS e nas vias internas do campus. ' +
      'Se não costuma passar por onde isso poderia ocorrer, marque "Não sei / não observei".');

  const freqItens = [
    '5. Com que frequência você viu motociclistas ou garupas sem capacete?',
    '6. Com que frequência você viu ocupantes de carros sem cinto de segurança?',
    '7. Com que frequência você viu veículos circulando na contramão?',
    '8. Com que frequência você viu veículos em velocidade que considera inadequada para o local?',
    '9. Com que frequência você viu veículos estacionados ou parados em locais que atrapalham pedestres ou outros veículos?',
    '10. Com que frequência você viveu ou presenciou situações de quase atropelamento ou quase colisão?',
  ];
  freqItens.forEach(function (t) {
    form.addMultipleChoiceItem().setTitle(t).setChoiceValues(FREQ).setRequired(true);
  });

  form.addSectionHeaderItem()
    .setTitle('Indique o quanto você concorda com cada afirmação.');

  form.addMultipleChoiceItem()
    .setTitle('11. Sinto-me seguro(a) ao circular A PÉ pelas vias internas do campus.')
    .setChoiceValues(LIKERT_NA).setRequired(true);

  form.addMultipleChoiceItem()
    .setTitle('12. Sinto-me seguro(a) ao circular DE VEÍCULO (carro, moto ou bicicleta) pelas vias internas do campus.')
    .setChoiceValues(LIKERT_NA).setRequired(true);

  form.addTextItem()
    .setTitle('13. Qual local das vias internas você considera mais perigoso? (opcional)')
    .setHelpText('Ex.: entrada principal, estacionamento do prédio X. Não escreva nomes de pessoas nem placas.')
    .setRequired(false);

  // ---------- Seção 4: apresentação neutra da plataforma ----------
  const pgPlat = form.addPageBreakItem()
    .setTitle('Parte 3 de 4 — Sobre a plataforma')
    .setHelpText(
      'A plataforma desenvolvida neste trabalho analisa vídeos das vias internas e gera INDICADORES ' +
      'AGREGADOS, como a quantidade de veículos por horário, os pontos de travessia mais usados e o ' +
      'número de ocorrências de motociclistas sem capacete e de veículos em contramão.\n\n' +
      'Ela NÃO identifica pessoas, NÃO faz reconhecimento facial, NÃO lê placas e NÃO aplica multas. ' +
      'Como todo sistema automático, ela pode errar; por isso, cada ocorrência é conferida por uma ' +
      'pessoa antes de entrar nos indicadores.\n\n' +
      'OPCIONAL: se quiser ver a plataforma funcionando antes de responder, abra ' + LINK_TESTE +
      ' em outra aba. Não precisa de cadastro. Lá você pode testar a detecção em imagens de exemplo ' +
      '(motociclistas sem capacete, motoristas sem cinto) ou numa foto sua, e ver câmeras públicas de ' +
      'trânsito. As fotos enviadas são analisadas e descartadas, e o teste não identifica você.');

  form.addSectionHeaderItem()
    .setTitle('O que há de novo na plataforma')
    .setHelpText(
      '• Link de teste sem cadastro: ' + LINK_TESTE + '\n' +
      '• Criação de conta de visitante na tela de entrada.\n' +
      '• Teste com imagens de exemplo (sem capacete, sem cinto, moto com 3 pessoas) ou com uma foto do celular ou do computador.\n' +
      '• Câmeras públicas de trânsito ao vivo, com contagem de veículos e regras desenhadas na imagem: ' +
      'PARE, proibido seguir em frente e faixa de pedestres.\n' +
      '• Em vídeo (câmera de segurança ou celular filmando a rua): alerta de animal abandonado (desce do veículo, ' +
      'o veículo vai embora e ele fica sozinho) e de animal solto em veículo andando (na janela, na caçamba ou na moto). ' +
      'São alertas para conferir, não provas.\n' +
      '• Para a equipe do projeto: um mapa 3D do campus com os locais das gravações e os pontos com mais ' +
      'ocorrências (não disponível no acesso de teste).\n\n' +
      'As imagens abaixo mostram as telas do acesso de teste.');
  adicionarTelas(form);

  const likertPlat = [
    '14. Indicadores de fluxo (horários de maior movimento, pontos de travessia mais usados) seriam úteis para a gestão do campus.',
    '15. Indicadores de condutas de risco (ex.: motociclistas sem capacete, contramão) ajudariam a planejar ações educativas.',
    '16. Indicadores de condutas de risco ajudariam a planejar melhorias na sinalização e nas vias.',
    '17. Eu apoiaria o uso de um sistema como este no campus, desde que não identificasse pessoas nem placas.',
    '18. Tenho preocupação com a privacidade em um sistema de monitoramento por câmeras, mesmo sem identificação de pessoas.',
    '19. Saber que as vias são monitoradas, mesmo sem identificação, me faria circular com mais cuidado.',
  ];
  likertPlat.forEach(function (t) {
    form.addMultipleChoiceItem().setTitle(t).setChoiceValues(LIKERT).setRequired(true);
  });

  const info = form.addCheckboxItem()
    .setTitle('20. Quais informações seriam mais úteis para melhorar a segurança no campus? (marque até 3)')
    .setChoiceValues([
      'Horários de maior movimento',
      'Pontos de travessia de pedestres mais usados',
      'Ocorrências de motociclistas sem capacete',
      'Ocorrências de contramão',
      'Ocorrências de velocidade inadequada',
      'Ocorrências de estacionamento irregular',
      'Evolução dos indicadores ao longo do semestre',
      'Nenhuma dessas seria útil',
    ])
    .setRequired(true);
  info.setValidation(FormApp.createCheckboxValidation()
    .setHelpText('Marque no máximo 3 opções.')
    .requireSelectAtMost(3)
    .build());

  const acoes = form.addCheckboxItem()
    .setTitle('21. A partir desses indicadores, quais ações você considera mais adequadas? (marque até 2)')
    .setChoiceValues([
      'Campanhas educativas',
      'Melhoria da sinalização (placas, faixas, pintura)',
      'Redutores de velocidade (lombadas, faixas elevadas)',
      'Orientação presencial por servidores ou vigilantes',
      'Painel eletrônico com mensagens educativas',
      'Nenhuma ação é necessária',
    ])
    .setRequired(true);
  acoes.setValidation(FormApp.createCheckboxValidation()
    .setHelpText('Marque no máximo 2 opções.')
    .requireSelectAtMost(2)
    .build());

  // ---------- Seção 5: comentários ----------
  form.addPageBreakItem().setTitle('Parte 4 de 4 — Comentários');
  form.addParagraphTextItem()
    .setTitle('22. Você tem sugestões ou comentários sobre a segurança nas vias do campus ou sobre a plataforma? (opcional)')
    .setHelpText('Não escreva nomes de pessoas, placas ou outros dados que permitam identificar alguém.')
    .setRequired(false);

  // v3: quem testou a plataforma (link da Parte 3) antes de responder. Permite comparar as respostas
  // da Parte 3 entre quem viu o sistema funcionando e quem só leu a descrição (H-c).
  form.addMultipleChoiceItem()
    .setTitle('23. Você testou a plataforma pelo link de teste da Parte 3?')
    .setChoiceValues(['Sim, antes de responder a Parte 3', 'Sim, mas só depois de responder a Parte 3', 'Não'])
    .setRequired(true);

  // ---------- Planilha de respostas e pasta ----------
  const ss = SpreadsheetApp.create('Respostas — questionário de percepção (TCC) ' + VERSAO);
  form.setDestination(FormApp.DestinationType.SPREADSHEET, ss.getId());

  if (PASTA_ID && PASTA_ID.indexOf('__') !== 0) {
    const pasta = DriveApp.getFolderById(PASTA_ID);
    DriveApp.getFileById(form.getId()).moveTo(pasta);
    DriveApp.getFileById(ss.getId()).moveTo(pasta);
  }

  Logger.log('Editar formulário: ' + form.getEditUrl());
  Logger.log('Link para responder: ' + form.getPublishedUrl());
  Logger.log('Planilha de respostas: ' + ss.getUrl());
}

// Insere os prints de PASTA_TELAS na posição atual do formulário. Pula o que não encontrar.
function adicionarTelas(form) {
  if (!PASTA_ID || PASTA_ID.indexOf('__') === 0) return;
  const sub = DriveApp.getFolderById(PASTA_ID).getFoldersByName(PASTA_TELAS);
  if (!sub.hasNext()) { Logger.log('Aviso: subpasta "' + PASTA_TELAS + '" não encontrada; prints não inseridos.'); return; }
  const pasta = sub.next();
  TELAS.forEach(function (t) {
    const arqs = pasta.getFilesByName(t[0]);
    if (!arqs.hasNext()) { Logger.log('Aviso: ' + t[0] + ' não encontrado em ' + PASTA_TELAS + '.'); return; }
    form.addImageItem()
      .setTitle(t[1])
      .setHelpText(t[2])
      .setImage(arqs.next().getBlob())
      .setAlignment(FormApp.Alignment.CENTER)
      .setWidth(600);
  });
}
