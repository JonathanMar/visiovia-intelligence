# Login e controle de acesso

O painel e toda a API exigem login (`AUTH_ENABLED=true`, padrão). Só ficam abertos `/health/*`, a tela
`/login` e os endpoints de entrar, sair e criar o primeiro administrador.

## Primeiro acesso

1. Reinicie o serviço (`./stop.sh && ./start.sh`) e abra <http://127.0.0.1:8000>.
2. Sem usuários no banco, a tela de login vira **"Primeiro acesso: criar o administrador"**. Por segurança, esse
   passo só funciona **na própria máquina do servidor**. Atrás de um proxy reverso, toda requisição parece local:
   nesse caso, crie o administrador pelo terminal **antes** de expor o serviço.
3. Para criar outras contas, use o menu do usuário (canto superior direito) → **Usuários e acessos**. O sistema
   gera uma **senha provisória**, mostrada uma única vez, e a pessoa define a própria senha no primeiro login.

Pelo terminal, para recuperar o acesso ou criar o administrador num servidor remoto:

```bash
python scripts/gerenciar_usuarios.py listar
python scripts/gerenciar_usuarios.py criar jonathan --papel admin --nome "Jonathan Marcon"
python scripts/gerenciar_usuarios.py redefinir-senha jonathan     # senha provisória + troca obrigatória
python scripts/gerenciar_usuarios.py desbloquear jonathan
```

O script usa o mesmo banco do `./start.sh` (`~/.local/share/visiovia-dev/visiovia.db`); outro banco se passa por
`SQLITE_PATH=...`.

## Papéis

| Papel | Pode |
|---|---|
| **administrador** | tudo, inclusive gerenciar usuários, ver a auditoria e as sessões e **apagar registros** |
| **operador** | validar detecções, operar o Live, enviar mídia, rodar lotes e configurar linha, zonas e gabarito |
| **leitor** | só consultar (painel, relatórios e exportações). Qualquer alteração devolve 403 |

A regra é aplicada no servidor (`core/auth_middleware.py`), e não só escondendo botões.

## Segurança

| Item | Como |
|---|---|
| Senha | scrypt (RFC 7914, n=2¹⁴, r=8, p=1) com sal aleatório por senha, somente biblioteca padrão. Mínimo de 10 caracteres, sem conter o usuário (NIST SP 800-63B: comprimento acima de regras de complexidade) |
| Sessão | token aleatório de 256 bits em cookie `HttpOnly`, `SameSite=Lax` e `Secure` quando a conexão é HTTPS. O banco guarda só o SHA-256 do token. Validade de 12 h e encerramento após 2 h sem uso (`AUTH_SESSION_HOURS`, `AUTH_IDLE_MINUTES`) |
| Força bruta | a conta é bloqueada por 15 min após 5 erros seguidos (`AUTH_MAX_FAILED`, `AUTH_LOCK_MINUTES`), com limite de 20 falhas por IP a cada 10 min. A mensagem é a mesma para usuário inexistente e senha errada, e o tempo de resposta também |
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
