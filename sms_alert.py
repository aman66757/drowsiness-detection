from datetime import datetime


def send_sms(phone_number, message):

    print("\n========== EMERGENCY ALERT ==========")

    print("Recipient:", phone_number)
    print("Time:", datetime.now())
    print("Message:", message)

    print("====================================")

    return True