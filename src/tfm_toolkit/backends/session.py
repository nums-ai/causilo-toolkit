"""Explicit bounded model residency with context-safe public refitting."""
import json
from threading import RLock
from .provenance import plain


class BackendSession:
    """Share one model per backend/task without sharing the wrong fitted context.

    Adapters capture copied training inputs in their fit callback. Every callback
    activation and prediction runs under the same lock. A previously prepared
    predictor therefore restores its own reference before use after another fit.
    Sessions require one fixed option profile per backend/task; refits count in
    end-to-end latency. Lifetime is explicit: retain the session across a sweep.
    """
    def __init__(self):
        self._lock = RLock()
        self._models, self._profiles, self._active = {}, {}, {}
        self.model_instances = 0
        self.context_fits = 0

    def prepare(self, key, options, create_model, fit_model):
        profile = json.dumps(plain(options), sort_keys=True)
        token = object()
        with self._lock:
            if key in self._profiles and self._profiles[key] != profile:
                raise ValueError('A backend session requires fixed options for each backend/task.')
            if key not in self._models:
                self._models[key] = create_model()
                self._profiles[key] = profile
                self.model_instances += 1
            model = self._models[key]
            self._active.pop(key, None)
            fit_model(model)
            self.context_fits += 1
            self._active[key] = token

        def invoke(operation):
            with self._lock:
                if self._active.get(key) is not token:
                    self._active.pop(key, None)
                    fit_model(model)
                    self.context_fits += 1
                    self._active[key] = token
                return operation(model)
        return model, invoke

    def statistics(self):
        with self._lock:
            return dict(model_instances=self.model_instances, context_fits=self.context_fits,
                        policy='public_fit_on_context_switch', serialized_session=True)
