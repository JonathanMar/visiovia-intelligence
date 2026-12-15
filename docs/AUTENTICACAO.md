# Login e controle de acesso

O painel e toda a API exigem login (`AUTH_ENABLED=true`, padrão). Só ficam abertos `/health/*`, a tela
`/login` e os endpoints de entrar, sair e criar o primeiro administrador.

## Primeiro acesso

1. Reinicie o serviço (`./stop.sh && ./start.sh`) e abra <http://127.0.0.1:8000>.
2. Sem usuários no banco, a tela de login vira **"Primeiro acesso: criar o administrador"**. Por segurança, esse
   passo só funciona **na própria máquina do servidor**. Atrás de um proxy reverso, toda requisição parece local:
   nesse caso, crie o administrador pelo terminal **antes** de expor o serviço.
3. Para criar outras contas, use o menu do usuário (canto superior direito) → **Usuários e acessos**. O sistema
   gera uma **senha provisória** curta (8 letras minúsculas e números, fácil de digitar no celular), mostrada uma única vez com o botão "Copiar mensagem de acesso". Ela vale por 72 h (`AUTH_TEMP_PASSWORD_HOURS`) e para um único acesso: no primeiro login a pessoa define a própria senha, sem precisar digitar a provisória de novo. A senha curta é segura nesse uso porque é aleatória, de uso único, com prazo e protegida pelo bloqueio de tentativas; a senha definitiva continua exigindo a política completa (abaixo).

Se você criou o administrador no fim da instalação (`setup`), o primeiro acesso já está feito: entre com ele.

Pelo terminal, para recuperar o acesso ou criar o administrador num servidor remoto, use o assistente
(`./scripts/configurar.sh usuarios`; Windows: `.\scripts\configurar.ps1 usuarios`) ou os comandos avulsos:

```bash
.venv/bin/python scripts/gerenciar_usuarios.py listar
.venv/bin/python scripts/gerenciar_usuarios.py criar <usuário> --papel admin --nome "<Nome completo>"
.venv/bin/python scripts/gerenciar_usuarios.py redefinir-senha <usuário>    # senha provisória + troca obrigatória
.venv/bin/python scripts/gerenciar_usuarios.py desbloquear <usuário>   # o bloqueio por endereço também some ao reiniciar o serviço
```

O script usa o mesmo banco do `./start.sh` (`~/.local/share/visiovia-dev/visiovia.db`); outro banco se passa por
`SQLITE_PATH=...`.

## Papéis

| Papel | Pode |
|---|---|
| **administrador** | tudo, inclusive gerenciar usuários, ver a auditoria e as sessões e **apagar registros** |
| **operador** | validar detecções, operar o Live, enviar mídia, rodar lotes e configurar linha, zonas e gabarito |
| **leitor** | só consultar (painel, relatórios e exportações). Qualquer alteração devolve 403 |
| **visitante** | só a **área de teste** (`/teste`): câmeras públicas do Live e teste de imagens. Não vê os vídeos gravados (nem o nome deles), detecções, quadros, relatórios nem o mapa do campus |

A regra é aplicada no servidor (`core/auth_middleware.py`), e não só escondendo botões.

## Acesso de teste (visitantes)

Para quem responde o questionário ou quer conhecer o sistema:

- **Link sem conta:** `https://<endereço>/demo` entra direto numa conta compartilhada de demonstração
  (usuário `visitante`, sem senha utilizável) e abre `/teste`. Sessão de 4 h; no máximo 10 entradas por
  endereço a cada 10 min e 300 sessões guardadas. Para desligar: desative o usuário `visitante` em
  Usuários, ou `DEMO_ENABLED=false`.
- **Criar conta:** a tela de login tem "Criar conta". A conta nasce com o papel visitante e segue a mesma
  política de senha; o administrador pode promovê-la em Usuários. Limite de 5 contas por endereço e 60 no
  total por hora. Para desligar: `AUTH_SIGNUP_ENABLED=false`.
- **Teste de imagens** (`POST /api/demo/detect`): 19 imagens de exemplo (moto sem capacete, motorista sem
  cinto, moto com 3+; 8 gravadas no campus com rostos e placas borrados, o resto de datasets CC BY 4.0;
  créditos em `static/demo/CREDITOS.md`) ou foto enviada do celular/computador
  (reduzida no próprio aparelho; até 10 MB e 25 megapixels). **Nada é gravado**: nem a imagem nem as
  detecções. Até 2 análises simultâneas e 20 por minuto por pessoa.
- **Câmeras ao vivo:** o visitante abre só câmeras públicas, e só quando o processamento está livre. A
  câmera que ele abre não grava detecções (não entra nos dados do TCC) e fecha sozinha depois de
  `DEMO_LIVE_MAX_MINUTES` (10). Se a equipe estiver processando um vídeo gravado, o visitante vê só
  "ocupado"; ele não fecha câmeras abertas pela equipe.
- `SURVEY_URL`: link do questionário; quando preenchido, `/teste` mostra "Responder o questionário".

## Segurança

| Item | Como |
|---|---|
| Senha | scrypt (RFC 7914, n=2¹⁴, r=8, p=1) com sal aleatório por senha, somente biblioteca padrão. Mínimo de 8 caracteres, com letra maiúscula, minúscula, número e símbolo, sem conter o usuário e fora de uma lista de senhas comuns como "Senha@123" (NIST SP 800-63B); a tela mostra cada requisito marcado ao vivo, com a mesma lista do servidor |
| Sessão | token aleatório de 256 bits em cookie `HttpOnly`, `SameSite=Lax` e `Secure` quando a conexão é HTTPS. O banco guarda só o SHA-256 do token. Validade de 12 h e encerramento após 2 h sem uso (`AUTH_SESSION_HOURS`, `AUTH_IDLE_MINUTES`) |
| Força bruta | após 5 erros seguidos (`AUTH_MAX_FAILED`) o par **usuário + endereço** fica bloqueado por 15 min (`AUTH_LOCK_MINUTES`): quem erra de fora não tranca o dono, que entra de outro endereço. Limite extra de 20 falhas por IP a cada 10 min, que também conta erros da senha atual na troca de senha. No máximo 4 verificações scrypt simultâneas. A resposta é idêntica (401, mesma mensagem e mesmo tempo) para usuário inexistente, senha errada e bloqueio, sem revelar quem existe |
| IP do visitante | vale o IP da conexão. O IP em `X-Vercel-Forwarded-For`/`X-Real-IP` só é aceito com o segredo do proxy (`PROXY_SECRET` no cabeçalho `X-Proxy-Secret`); sem ele, quem chama o túnel direto não consegue forjar o IP |
| Cabeçalhos | todas as respostas: CSP (com `frame-ancestors 'none'`), `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy`, HSTS sob HTTPS; API, painel e login com `Cache-Control: no-store`. Scripts do CDN com SRI |
| Entrada | `camera_id`, classes corrigidas e observações recusam marcação HTML (422) e o painel escapa tudo o que vem do banco (XSS armazenado). A exportação da validação fica presa a `models_local/validation`. O lote por pasta aceita só o projeto, os datasets e `BATCH_ALLOWED_DIRS`. Vídeo enviado gravado em blocos, com teto `UPLOAD_VIDEO_MAX_MB`, e apagado ao fim |
| Conexões longas | o stream do Ao Vivo revalida a sessão a cada 30 s (logout ou desativação encerram o vídeo) |
| CSRF | `SameSite=Lax`, e requisições que alteram dados com `Origin` de outro host são recusadas |
| Revogação | trocar a senha encerra as outras sessões. Redefinir a senha, mudar o papel ou desativar a conta encerram todas as sessões do usuário |
| Último administrador | não pode ser rebaixado nem desativado |
| Auditoria | tabela `audit_log` com login, falhas, bloqueios, logout, troca de senha, criação e alteração de usuários, **cada validação** e cada exclusão de registros, com usuário, data/hora (UTC) e IP. Visível em menu → Auditoria |

## Autoria da validação (relevante para o TCC)

Cada validação grava `validated_by` (usuário) e `validated_at` no registro da detecção, e um evento `validation`
na auditoria com o histórico completo, inclusive revalidações. Isso permite:

- declarar quem validou cada amostra;
- medir a **concordância entre avaliadores** (seção 9 do protocolo: segunda revisão cega de 10% das unidades),
  com uma conta por avaliador.

## LGPD

Os dados pessoais guardados são nome de usuário, nome completo (opcional), IP e navegador das sessões e da
auditoria. A finalidade é controle de acesso e rastreabilidade da validação científica. As senhas não são
recuperáveis, apenas redefiníveis.

## Desativar (desenvolvimento)

`AUTH_ENABLED=false ./start.sh` abre tudo sem login. Não use com o servidor acessível na rede.
