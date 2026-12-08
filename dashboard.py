import hmac
import os
import re
import secrets
import sqlite3
import tempfile
import uuid
from functools import wraps
from typing import Callable, Optional, TypeVar

from flask import (
    Flask,
    abort,
    flash,
    g,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)

from auth import (
    AuthStore,
    LastActiveAdministratorError,
    hash_password,
    verify_password,
    EMAIL_PATTERN,
    ROLES,
)
from database import Database
from datetime import datetime, timedelta

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_urlsafe(32)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "").lower()
    == "true",
    MAX_CONTENT_LENGTH=1024 * 1024 * 1024,
)

database = Database()
auth_store = AuthStore()

IMAGE_FOLDER = os.path.abspath("images")
VIDEO_UPLOAD_FOLDER = os.path.abspath(os.path.join("videos", "uploads"))
PROCESSED_VIDEO_FOLDER = os.path.abspath(
    os.path.join("output", "processed_videos")
)
PASSWORD_MIN_LENGTH = 12
ROLE_LABELS = {
    "admin": "Administrator",
    "traffic_officer": "Traffic Officer",
    "supervisor": "Supervisor",
}
ALLOWED_VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".webm"}
F = TypeVar("F", bound=Callable)


def csrf_token() -> str:
    token = session.get("_csrf_token")
    if token is None:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


app.jinja_env.globals["csrf_token"] = csrf_token
def establish_login_session(user_id):
    csrf = session.get("_csrf_token")

    session.clear()

    if csrf:
        session["_csrf_token"] = csrf

    session["user_id"] = user_id
    session["dashboard_login_grant"] = True


@app.before_request
def validate_csrf_token() -> None:
    if request.method == "POST":
        supplied_token = request.form.get("csrf_token", "")
        stored_token = session.get("_csrf_token", "")
        if not stored_token or not hmac.compare_digest(
            supplied_token, stored_token
        ):
            abort(400, description="Invalid or missing CSRF token.")


def login_required(view: F) -> F:
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        user_id = session.get("user_id")
        user = auth_store.get_user_by_id(user_id) if user_id else None
        if user is None or not user["is_active"]:
            session.pop("user_id", None)
            if not auth_store.has_users():
                return redirect(url_for("setup"))
            flash("Please sign in to continue.", "error")
            return redirect(url_for("login"))
        g.user = user
        return view(*args, **kwargs)

    return wrapped_view


def dashboard_visit_required(view: F) -> F:
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        login_grant = session.pop("dashboard_login_grant", False)
        expected_refresh_token = session.pop(
            "dashboard_auto_refresh_token", None
        )
        supplied_refresh_token = request.args.get("auto_refresh", "")
        is_auto_refresh = (
            isinstance(expected_refresh_token, str)
            and bool(expected_refresh_token)
            and hmac.compare_digest(
                expected_refresh_token, supplied_refresh_token
            )
        )
        if login_grant is not True and not is_auto_refresh:
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped_view


def admin_required(view: F) -> F:
    @wraps(view)
    @login_required
    def wrapped_view(*args, **kwargs):
        if g.user["role"] != "admin":
            abort(403)
        return view(*args, **kwargs)

    return wrapped_view


def roles_required(*roles: str):
    def decorator(view: F) -> F:
        @wraps(view)
        @login_required
        def wrapped_view(*args, **kwargs):
            if g.user["role"] not in roles:
                abort(403)
            return view(*args, **kwargs)

        return wrapped_view

    return decorator


def valid_account_fields(
    email: str, display_name: str, password: Optional[str] = None
) -> Optional[str]:
    if len(email) > 254 or not re.fullmatch(EMAIL_PATTERN, email):
        return "Enter a valid email address."
    if not display_name or len(display_name) > 80:
        return "Display name is required and must be 80 characters or fewer."
    if password is not None and len(password) < PASSWORD_MIN_LENGTH:
        return "Password must be at least 12 characters."
    return None


@app.route("/")
def index():
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
@dashboard_visit_required
def dashboard():

    auto_refresh_token = secrets.token_urlsafe(32)
    session["dashboard_auto_refresh_token"] = auto_refresh_token
    violations = database.get_violations()

    total = len(violations)

    red_count = sum(
        1 for v in violations
        if v[2] == "Red Light Violation"
    )

    # Count both Lane Violation and Potential Lane Violation
    lane_count = sum(
        1 for v in violations
        if v[2] in ("Lane Violation", "Potential Lane Violation")
    )

    vehicle_count = len(
        set(v[1] for v in violations if v[1] is not None)
    )

    # Last 7 days statistics
    today = datetime.now().date()

    labels = []
    daily_counts = []

    for offset in range(6, -1, -1):

        day = today - timedelta(days=offset)

        labels.append(day.strftime("%d %b"))

        count = 0

        for record in violations:

            try:
                record_day = datetime.strptime(
                    record[3],
                    "%Y-%m-%d %H:%M:%S"
                ).date()

                if record_day == day:
                    count += 1

            except (ValueError, TypeError):
                continue

        daily_counts.append(count)

    recent_violations = violations[:5]

    return render_template(
        "dashboard.html",
        violations=violations,
        recent_violations=recent_violations,
        total=total,
        red_count=red_count,
        lane_count=lane_count,
        vehicle_count=vehicle_count,
        chart_labels=labels,
        daily_counts=daily_counts,
        user_role=g.user["role"],
        role_label=ROLE_LABELS[g.user["role"]],
        auto_refresh_url=url_for(
            "dashboard", auto_refresh=auto_refresh_token
        ),
    )


@app.route("/setup", methods=["GET", "POST"])
def setup():
    if auth_store.has_users():
        return redirect(url_for("login"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        display_name = request.form.get("display_name", "").strip()
        password = request.form.get("password", "")
        error = valid_account_fields(email, display_name, password)
        if error:
            flash(error, "error")
        else:
            created = auth_store.create_first_admin(
                email, display_name, hash_password(password)
            )
            if created:
                flash("Administrator account created. Please sign in to continue.", "success")
                return redirect(url_for("login"))
            return redirect(url_for("login"))

    return render_template("setup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if not auth_store.has_users():
        return redirect(url_for("setup"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        selected_role = request.form.get("role", "")
        password = request.form.get("password", "")
        user = auth_store.get_user_by_login(email)
        if (
            selected_role in ROLES
            and user is not None
            and user["is_active"]
            and user["role"] == selected_role
            and verify_password(password, user["password_hash"])
        ):
            establish_login_session(user["id"])
            return redirect(url_for("dashboard"))
        flash("Invalid email, role, or password, or this account is inactive.", "error")

    return render_template(
        "login.html",
        selected_role=request.form.get("role", ""),
    )


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    session.clear()
    flash("You have been signed out.", "success")
    return redirect(url_for("login"))


@app.route("/users", methods=["GET", "POST"])
@admin_required
def users():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        display_name = request.form.get("display_name", "").strip()
        password = request.form.get("password", "")
        role = request.form.get("role", "")
        error = valid_account_fields(email, display_name, password)
        if error:
            flash(error, "error")
        elif role not in ROLES:
            flash("Choose a valid account role.", "error")
        else:
            try:
                auth_store.create_user(
                    email, display_name, hash_password(password), role
                )
            except sqlite3.IntegrityError:
                flash("That email address is already in use.", "error")
            else:
                flash("User account created.", "success")
                return redirect(url_for("users"))

    auto_refresh_token = secrets.token_urlsafe(32)
    session["dashboard_auto_refresh_token"] = auto_refresh_token
    return render_template(
        "users.html",
        users=auth_store.list_users(),
        current_user_id=g.user["id"],
        role_labels=ROLE_LABELS,
        dashboard_url=url_for(
            "dashboard", auto_refresh=auto_refresh_token
        ),
    )


@app.route("/users/<int:user_id>/update", methods=["POST"])
@admin_required
def update_user(user_id: int):
    email = request.form.get("email", "").strip().lower()
    display_name = request.form.get("display_name", "").strip()
    password = request.form.get("password", "")
    role = request.form.get("role", "")
    error = valid_account_fields(
        email, display_name, password if password else None
    )
    if error:
        flash(error, "error")
    elif role not in ROLES:
        flash("Choose a valid account role.", "error")
    else:
        try:
            auth_store.update_user(
                user_id,
                email,
                display_name,
                role,
                hash_password(password) if password else None,
            )
        except LastActiveAdministratorError:
            flash("The last active administrator cannot be demoted.", "error")
        except LookupError:
            flash("That user account no longer exists.", "error")
        except sqlite3.IntegrityError:
            flash("That email address is already in use.", "error")
        else:
            flash("User account updated.", "success")
            return redirect(url_for("users"))
    return redirect(url_for("users"))


@app.route("/users/<int:user_id>/status", methods=["POST"])
@admin_required
def update_user_status(user_id: int):
    requested_status = request.form.get("is_active")
    if requested_status not in ("0", "1"):
        flash("Choose a valid account status.", "error")
        return redirect(url_for("users"))
    is_active = requested_status == "1"
    try:
        auth_store.set_user_active(user_id, is_active)
    except LastActiveAdministratorError:
        flash("The last active administrator cannot be deactivated.", "error")
    except LookupError:
        flash("That user account no longer exists.", "error")
    else:
        flash("User account status updated.", "success")
    return redirect(url_for("users"))


@app.route("/users/<int:user_id>/delete", methods=["POST"])
@admin_required
def delete_user(user_id: int):
    if user_id == g.user["id"]:
        flash("You cannot delete the account you are currently using.", "error")
        return redirect(url_for("users"))

    try:
        auth_store.delete_user(user_id)
    except LastActiveAdministratorError:
        flash("The last active administrator cannot be deleted.", "error")
    except LookupError:
        flash("That user account no longer exists.", "error")
    else:
        flash("User account deleted.", "success")
    return redirect(url_for("users"))


@app.route("/process-video", methods=["GET", "POST"])
@roles_required("admin", "traffic_officer")
def video_processing_page():
    if request.method == "GET":
        auto_refresh_token = secrets.token_urlsafe(32)
        session["dashboard_auto_refresh_token"] = auto_refresh_token
        processed_result = session.get("processed_video_result")
        if processed_result and "batch_id" in processed_result:
            batch_id = processed_result["batch_id"]
            violation_rows = database.get_violations_for_batch(batch_id)
            processed_result = {
                **processed_result,
                "red_light_violations": [],
                "lane_violations": [],
            }
            for vehicle_id, violation_type, timestamp, image_path in violation_rows:
                violation = {
                    "vehicle_id": vehicle_id,
                    "violation_type": violation_type,
                    "timestamp": timestamp,
                    "evidence_filename": os.path.basename(
                        image_path.replace("\\", "/")
                    ),
                }
                if violation_type == "Red Light Violation":
                    processed_result["red_light_violations"].append(violation)
                elif violation_type in (
                    "Lane Violation",
                    "Potential Lane Violation",
                ):
                    processed_result["lane_violations"].append(violation)
        elif processed_result:
            session.pop("processed_video_result", None)
            processed_result = None
        return render_template(
            "video_processing.html",
            dashboard_url=url_for(
                "dashboard", auto_refresh=auto_refresh_token
            ),
            processed_result=processed_result,
        )

    upload = request.files.get("video")
    if upload is None or not upload.filename:
        flash("Choose a video file to process.", "error")
        return redirect(url_for("video_processing_page"))

    extension = os.path.splitext(upload.filename)[1].lower()
    if extension not in ALLOWED_VIDEO_EXTENSIONS:
        flash("Choose a supported video file (MP4, MOV, AVI, MKV, or WEBM).", "error")
        return redirect(url_for("video_processing_page"))

    import cv2
    from video_processing import VideoProcessingError, process_uploaded_video

    os.makedirs(VIDEO_UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(PROCESSED_VIDEO_FOLDER, exist_ok=True)
    output_filename = f"{uuid.uuid4().hex}.mp4"
    output_path = os.path.join(PROCESSED_VIDEO_FOLDER, output_filename)
    batch_id = uuid.uuid4().hex
    session.pop("processed_video_result", None)

    with tempfile.TemporaryDirectory(
        prefix="video-processing-",
        dir=VIDEO_UPLOAD_FOLDER,
    ) as working_directory:
        source_path = os.path.join(working_directory, f"source{extension}")
        evidence_folder = os.path.join(working_directory, "evidence")
        try:
            upload.save(source_path)
            result = process_uploaded_video(
                source_path,
                output_path,
                evidence_folder,
                IMAGE_FOLDER,
                database,
                batch_id,
            )
        except (
            OSError,
            sqlite3.Error,
            VideoProcessingError,
            cv2.error,
        ) as error:
            if os.path.isfile(output_path):
                os.remove(output_path)
            flash(f"Video processing failed: {error}", "error")
            return redirect(url_for("video_processing_page"))

    session["processed_video_result"] = {
        "batch_id": batch_id,
        "filename": output_filename,
        **result,
    }
    return redirect(url_for("video_processing_page"))


@app.route("/processed-videos/<path:filename>")
@roles_required("admin", "traffic_officer")
def processed_video(filename: str):
    return send_from_directory(
        PROCESSED_VIDEO_FOLDER,
        filename,
        as_attachment=False,
    )


@app.errorhandler(413)
def request_entity_too_large(_error):
    return "The video upload exceeds the 1 GB limit.", 413


@app.route("/images/<path:filename>")
@login_required
def evidence(filename):

    return send_from_directory(
        IMAGE_FOLDER,
        filename
    )


if __name__ == "__main__":

    app.run(debug=True)