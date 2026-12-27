# Security

BlueDiver can see a screen and use a mouse and keyboard, so we take reports
seriously.

## Report a problem

Email [security@reactor.inc](mailto:security@reactor.inc) with "BlueDiver security" in the
subject. Please do not open a public issue. Tell us what you found, how to repeat
it, and which client and model you used. Leave out keys and private screenshots.

Only the latest version on `main` gets fixes.

## What counts

- A flagged action that runs without the user agreeing to it.
- An action that carries on after Stop, or after the user takes the pointer.
- Typing into a field that macOS marks as a password.
- A screen, a recording or a key that goes anywhere but the deployment and the
  speech service the user chose.

## Known limits

These are documented, so they are not new reports. Ideas for improving them are
welcome as issues.

- Text on the screen can try to steer the model (prompt injection). The client's
  confirmations limit the harm. They do not remove the risk.
- The model can click the wrong thing, or say it finished when it did not.
- The Python client judges a desktop click by the model's own description of it.

See [You stay in charge](README.md#you-stay-in-charge) for how the safeguards work.
