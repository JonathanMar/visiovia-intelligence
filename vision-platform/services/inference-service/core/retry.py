"""
Utilitário de retry com backoff exponencial + jitter.

Uso nos workers:

    from core.retry import ExponentialBackoff

    backoff = ExponentialBackoff(base=1.0, cap=60.0, logger=logger, context="CAPTURE")

    while True:
        try:
            frame = stream.read()
            backoff.reset()                     # sucesso — reseta o backoff
            frame_queue.put_nowait(frame)
        except Exception as e:
            backoff.wait(e)                     # loga e aguarda antes de retry
"""

import logging
import random
import time


class ExponentialBackoff:
    """
    Implementa espera exponencial com jitter completo (full jitter).

    O intervalo de espera cresce como:
        sleep = random(0, min(cap, base * 2^attempt))

    O jitter completo distribui a carga de reconexão uniformemente e evita
    a "thundering herd" em caso de restart simultâneo de múltiplos workers.

    Attributes:
        base:    Duração base em segundos (padrão: 1.0s).
        cap:     Duração máxima de espera em segundos (padrão: 60.0s).
        context: Prefixo de log para identificar o worker.
    """

    def __init__(
        self,
        base: float = 1.0,
        cap: float = 60.0,
        logger: logging.Logger | None = None,
        context: str = "WORKER",
    ) -> None:
        self.base = base
        self.cap = cap
        self.context = context
        self._logger = logger or logging.getLogger(__name__)
        self._attempt = 0

    def reset(self) -> None:
        """Reseta o contador de tentativas após uma operação bem-sucedida."""
        if self._attempt > 0:
            self._logger.info(
                "[%s] Operação bem-sucedida após %d tentativa(s). Backoff resetado.",
                self.context,
                self._attempt,
            )
        self._attempt = 0

    def wait(self, error: Exception | None = None) -> None:
        """
        Loga o erro, incrementa o contador e aguarda o próximo intervalo.

        Args:
            error: Exceção que causou a falha (opcional, usada no log).
        """
        self._attempt += 1
        sleep_time = random.uniform(0, min(self.cap, self.base * (2 ** self._attempt)))

        if error is not None:
            self._logger.warning(
                "[%s] Erro (tentativa %d): %s. Aguardando %.1fs antes de retry.",
                self.context,
                self._attempt,
                error,
                sleep_time,
            )
        else:
            self._logger.warning(
                "[%s] Tentativa %d. Aguardando %.1fs.",
                self.context,
                self._attempt,
                sleep_time,
            )

        time.sleep(sleep_time)

    @property
    def attempt(self) -> int:
        """Número de tentativas consecutivas com falha."""
        return self._attempt
