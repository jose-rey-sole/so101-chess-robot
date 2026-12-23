"""Rutas ESTABLES de las camaras (por identificador USB): los numeros /dev/videoN cambian al reconectarlas."""
FIXED_DEV = "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._REDRAGON_Live_Camera_SN0001-video-index0"     # Redragon: camara FIJA (eye-to-hand)
WRIST_DEV = "/dev/v4l/by-id/usb-Arducam_Arducam_5MP_USB_Camera_YL20240927V0-video-index0"      # Arducam: camara de MUNECA (eye-in-hand)
