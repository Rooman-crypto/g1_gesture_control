"""Every text in the window, in English and Finnish. The arguments use their own names as keys."""

LANGUAGES = {"English": "en", "Suomi": "fi"}  # the name in the menu -> the key in TEXT

TEXT = {
    "en": {
        "title": "G1 launcher",
        "ROBOT": "ROBOT",
        "CAMERA": "CAMERA",
        "mode": "Mode",
        "hanging": "Hanging from the gantry",
        "iface": "Robot's network interface",
        "policy": "Policy file (balance)",
        "imu-pitch": "IMU pitch correction (degrees)",
        "speed": "Fastest arm speed (rad/s)",
        "camera": "Camera number",
        "model": "Pose model",
        "host": "Player's IP (empty = automatic)",
        "mirror": "Mirror my movements",
        "browse": "Browse",
        "policy_files": "Policy files",
        "start_ROBOT": "Start robot",
        "start_CAMERA": "Start camera",
        "open_dashboard": "Open dashboard (when the player is running)",
        "iface_missing": "Fill in the robot's network interface first.",
        "start_failed": "Could not start:",
    },
    "fi": {
        "title": "G1-käynnistin",
        "ROBOT": "ROBOTTI",
        "CAMERA": "KAMERA",
        "mode": "Tila",
        "hanging": "Riippuu nostotelineestä",
        "iface": "Robotin verkkoliitäntä",
        "policy": "Ohjausmalli (tasapaino)",
        "imu-pitch": "IMU:n kallistuskorjaus (astetta)",
        "speed": "Käsivarsien enimmäisnopeus (rad/s)",
        "camera": "Kameran numero",
        "model": "Asennontunnistusmalli",
        "host": "Playerin IP (tyhjä = automaattinen)",
        "mirror": "Peilaa liikkeeni",
        "browse": "Selaa",
        "policy_files": "Ohjausmallit",
        "start_ROBOT": "Käynnistä robotti",
        "start_CAMERA": "Käynnistä kamera",
        "open_dashboard": "Avaa valvontasivu (kun player on käynnissä)",
        "iface_missing": "Täytä ensin robotin verkkoliitäntä.",
        "start_failed": "Käynnistys epäonnistui:",
    },
}


def t(key, language):
    """The text for this key; English if the translation is missing."""
    return TEXT[language].get(key, TEXT["en"][key])
