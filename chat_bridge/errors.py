class APIError(Exception):
    def __init__(self, message, param=None, code="invalid_request", status=400, details=None):
        super().__init__(message)
        self.param, self.code, self.status = param, code, status
        self.details = details or {}

    def body(self):
        kind = "server_error" if self.status >= 500 else "invalid_request_error"
        return {
            "error": {
                **self.details,
                "message": str(self),
                "type": self.details.get("type", kind),
                "param": self.param,
                "code": self.code,
            }
        }


def unsupported(message, param):
    raise APIError(message, param, "unsupported_parameter")
