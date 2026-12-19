from sms_alert import send_sms

phone_number = "+919028816667"

message = """
DRIVER DROWSINESS ALERT!

Possible drowsiness detected.

Please contact the driver immediately.
"""

result = send_sms(phone_number, message)

if result:
    print("TEST PASSED")
else:
    print("TEST FAILED")