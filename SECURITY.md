# Política de segurança

## Versões com suporte

| Versão | Suporte |
|---|---|
| 1.0.x (`main`) | sim |
| anteriores | não |

## Como relatar uma vulnerabilidade

**Não abra uma issue pública.** Use o relato privado do GitHub:
[**Security → Report a vulnerability**](https://github.com/JonathanMar/visiovia-intelligence/security/advisories/new).

Inclua o que for possível: a rota ou o arquivo afetado, os passos para reproduzir, o impacto e uma sugestão de
correção. A resposta inicial vem em até 7 dias. Pedimos que a falha não seja divulgada antes da correção.

## O que está no escopo

- Login, sessões, papéis e trilha de auditoria (`api/auth.py`, `core/auth_middleware.py`, `core/security.py`).
- Envio de arquivos (imagens, vídeos, lotes) e acesso a caminhos do servidor.
- Exposição de imagens de pessoas, vídeos gravados ou dados de câmeras a quem não deveria vê-los (por exemplo, o papel
  visitante).
- Injeção (SQL, comandos, HTML/JS no painel) e falsificação de requisições.

## Boas práticas de quem instala

- Não exponha a porta 8000 direto na internet: use HTTPS na frente (proxy reverso) e defina `AUTH_ALLOWED_ORIGINS`.
- Mantenha o `.env` fora do Git e com permissão restrita (os scripts de instalação já criam com `600` no Linux).
- Desligue o cadastro aberto e o link de demonstração se não precisar deles (`AUTH_SIGNUP_ENABLED=false`,
  `DEMO_ENABLED=false`).
- As imagens das detecções são dados pessoais (LGPD): defina quem pode vê-las e por quanto tempo ficam guardadas.

Detalhes do login e da segurança em [docs/AUTENTICACAO.md](docs/AUTENTICACAO.md).
