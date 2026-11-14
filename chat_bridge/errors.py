class APIError(Exception):
    def __init__(
        self, message, param=None, code="invalid_request", status=400, details=None, headers=None
    ):
        super().__init__(message)
        self.param, self.code, self.status = param, code, status
        self.details = details or {}
        self.headers = headers or {}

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


def upstream_error(detail, status=502, fallback="Backend returned an error."):
    if isinstance(detail, str):
        detail = {"message": detail}
    if not isinstance(detail, dict):
        detail = {}
    return APIError(
        detail.get("message") or fallback,
        detail.get("param"),
        detail.get("code") or "upstream_error",
        status,
        details=detail,
    )


def unsupported(message, param):
    raise APIError(message, param, "unsupported_parameter")
