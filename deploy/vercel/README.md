# Deploy: painel na Vercel, backend no PC (GPU)

```
navegador ──HTTPS──► visiovia.vercel.app ──proxy──► Tailscale Funnel ──► 127.0.0.1:8000 (uvicorn, GPU)
```

A Vercel não executa Python aqui: ela só dá o domínio e repassa **todas** as rotas
(painel, login, API e stream SSE) para o backend no PC, exposto pelo Tailscale Funnel.
Como tudo passa pelo mesmo domínio, o cookie de sessão continua `HttpOnly`/`SameSite=Lax`
e não é preciso CORS.

## Subir

1. Backend com GPU, só na interface local:
   `INFERENCE_DEVICE=auto ./start.sh` (escuta em 127.0.0.1:8000).
2. Crie o administrador **antes** de expor: abra http://127.0.0.1:8000 no próprio PC
   (pelo túnel o cadastro inicial é recusado de propósito).
3. Libere o domínio da Vercel no backend: em `vision-platform/services/inference-service/.env`
   (não versionado) ponha `AUTH_ALLOWED_ORIGINS=https://visiovia-intelligence.vercel.app` e
   reinicie. Sem isso o login pela Vercel volta `403 bad_origin`: o proxy não repassa o
   domínio original em `X-Forwarded-Host`.
4. Túnel público: `tailscale funnel --bg 8000` (desligar: `tailscale funnel --bg 8000 off`).
5. Vercel (da raiz do repositório; o `.vercelignore` envia só esta pasta e o projeto usa
   Root Directory `deploy/vercel`): `npx vercel deploy --prod`.

Se o nome da máquina no Tailscale mudar, ajuste `destination` em `vercel.json`.

## Limites conhecidos

- A Vercel encerra requisições repassadas após **120 s**. O stream do Ao Vivo (SSE)
  reconecta sozinho; aparece "Reconectando..." por um instante a cada 2 min.
- Uploads de vídeo grandes podem esbarrar em limites de tamanho/tempo do proxy da Vercel;
  nesse caso, envie pelo painel direto no PC (http://127.0.0.1:8000).
- O backend só funciona com o PC ligado e o túnel ativo.

## Segurança

- Login obrigatório (`AUTH_ENABLED=true`), cookie `Secure` automático via `X-Forwarded-Proto`.
- `/api/auth/setup` recusa qualquer requisição com cabeçalhos de proxy/túnel.
- Limite de tentativas por IP usa o IP real do visitante enviado pela Vercel; o bloqueio por
  conta continua valendo.
- `noindex` e `robots.txt` evitam indexação por buscadores.
