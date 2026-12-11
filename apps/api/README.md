# ADIP API (FastAPI)

Slice 1: authentication, roles, projects, requirements, architectures and an audit log.

## Run it without Docker (SQLite, nothing else to install)

```
cd apps/api
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000/docs for the interactive API page (development only).
In dev, tables are created automatically and a temporary signing key is used, so logins reset when the server restarts.

## Run it with Docker (PostgreSQL + Redis + API)

```
copy .env.example .env          # then edit .env and replace every CHANGE_ME
docker compose up --build
```

## Tests

```
cd apps/api
pytest
```
To run the same tests on PostgreSQL: set `ADIP_TEST_DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/dbname` first.

## Settings (environment variables, prefix `ADIP_`)

| Name | Default | Meaning |
|---|---|---|
| `ENV` | `dev` | `dev`, `test` or `prod`. `prod` requires a secret key, forbids `*` in CORS and hides `/docs`. |
| `DATABASE_URL` | `sqlite:///./adip_dev.db` | PostgreSQL in production. |
| `SECRET_KEY` | (random in dev) | Signs login tokens. 32+ characters. Never put it in code. |
| `ACCESS_TOKEN_MINUTES` | `60` | Token lifetime. |
| `CORS_ORIGINS` | `["http://localhost:5173"]` | Allowed browser origins. |
| `ALLOW_REGISTRATION` | `true` | Set `false` to close self-signup. |
| `ADMIN_EMAIL`, `ADMIN_PASSWORD` | unset | Creates a first admin at start-up. |
| `RATE_LIMIT_AUTH_PER_MINUTE` | `10` | Login/register attempts per IP per minute. |

## Endpoints (`/api/v1`)

| Method and path | Who | What |
|---|---|---|
| `POST /auth/register` | anyone | New account (always role `engineer`). |
| `POST /auth/login` | anyone | Returns a bearer token. |
| `GET /auth/me` | signed in | The current user. |
| `POST /projects`, `GET /projects`, `GET /projects/{id}`, `DELETE /projects/{id}` | engineer, admin (viewer: read only) | Projects. You only see your own; admins see all. |
| `POST /requirements`, `GET /requirements?project_id=` | engineer, admin (write); all (read) | Requirement sets; the newest is current. |
| `POST /architectures`, `GET /architectures?project_id=`, `GET /architectures/{id}` | same | Architecture config plus its graph, checked for consistency. |

## Roles

- `admin`: sees and changes every project.
- `engineer`: creates and changes their own projects.
- `viewer`: read-only.

## Security notes

- Passwords are hashed with scrypt (random salt); login errors never reveal whether an email exists.
- Tokens are signed JWTs (HS256, pinned), checked for expiry; the user's role is re-read from the database on every request.
- Another user's project returns 404, not 403, so ids cannot be probed.
- Every login, denial and change is written to `audit_log` (no passwords or tokens).
- Request bodies are size-limited, unexpected fields are rejected, and error responses never include stack traces.
- Not done yet (later slices): Redis-backed rate limiting, refresh tokens, password reset, dependency scanning in CI.
