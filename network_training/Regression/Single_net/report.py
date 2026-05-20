def report(CODE_NAME):
  # Creating the respective object along with the gmail login and port number
  from smtplib import SMTP

  email_mine  = "fismatcom.py1@gmail.com"
  password_mine  = "kuwfpepwzukdydwd"
  email1 = "luanorion@hotmail.com"
  email2 = "luanorion1@gmail.com"
  email3 = "cruzfabiano219@gmail.com"
  CODE_NAME = str(CODE_NAME)

  smtp_port = SMTP("smtp.gmail.com", 587)# Establishing a connection to the SMTP server with Transport Layer Security (TLS) mode
  smtp_port.ehlo()# Informing the client to establish a secure connection, either to a TLS or SSL
  smtp_port.starttls()# Logging into your account
  smtp_port.login(email_mine , password_mine)

  # Creating the contents of the email
  subject = f"[Barauna's Report] {CODE_NAME} has Finish"
  body = f"\nCongratulations \n\n{CODE_NAME}\n\nHas finished"
  final_message = f"Subject: {subject} \n \n {body}"

  # Creating the list of email addresses
  address_list = [email1, email2, email3]
  smtp_port.sendmail(email_mine, address_list, final_message)
  print("Email Sent")
  smtp_port.quit()
