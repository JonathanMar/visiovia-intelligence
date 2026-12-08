# Deploy contínuo (CD) nesta máquina

O site na Vercel só repassa as requisições (rewrite) para o servidor desta máquina via
Tailscale. Então "implantar" = atualizar o código aqui e reiniciar o serviço.

```
PR → esteira no GitHub Actions (.github/workflows/testes.yml) → merge na main
   → timer daqui (a cada 2 min) vê o commit novo com a esteira verde
   → atualiza ~/.local/share/visiovia-deploy/app → roda os testes aqui → reinicia
   → confere /health/live → se falhar, volta para o commit anterior
```

**Por que pull e não runner self-hosted:** o repositório é público. Um runner nesta máquina
poderia executar código de PR de fork. Aqui só roda o que já está na `main` e passou no CI,
e nada do GitHub tem acesso à máquina.

## Instalar (uma vez)

```bash
./deploy/local-cd/install.sh
```

Se o servidor estiver rodando à mão no terminal, pare-o (Ctrl+C) e rode
`systemctl --user start visiovia.service`.

O serviço roda de uma **cópia dedicada da main** (`~/.local/share/visiovia-deploy/app`): trocar
de branch na pasta de desenvolvimento não muda mais o site. Modelos (`models_local`), vídeos
(`videos_local`), o `.env` e os dados de `validacao/` (zonas, locais do campus) continuam sendo
os da pasta de desenvolvimento (links simbólicos e `~/.config/visiovia/visiovia.env`).

## Dia a dia

| Para | Comando |
|---|---|
| Ver o servidor | `systemctl --user status visiovia` |
| Log do servidor | `journalctl --user -u visiovia -f` |
| Log dos deploys | `journalctl --user -u visiovia-deploy -f` |
| Implantar agora (sem esperar 2 min) | `systemctl --user start visiovia-deploy` |
| Pausar deploys (gravação longa, banca) | `touch ~/.config/visiovia/pausar-deploy` |
| Voltar a implantar | `rm ~/.config/visiovia/pausar-deploy` |
| Reiniciar à mão | `systemctl --user restart visiovia` |

Um deploy **reinicia o servidor**: o processamento de vídeo em andamento é interrompido.
Pause os deploys antes de processar vídeos longos.

Um commit que falhou (esteira vermelha, testes locais ou health check) não é tentado de novo;
o próximo commit na `main` é. O último implantado fica em `~/.local/share/visiovia-deploy/implantado`.
