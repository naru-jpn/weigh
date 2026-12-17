# Security policy

## Report a vulnerability privately

Use **Security → Report a vulnerability** on the [repository's Security
page](https://github.com/naru-jpn/weigh/security) when available. If the form
is unavailable, contact a maintainer through an existing private channel.
Keep vulnerability details out of issues, pull requests and public discussions.

Include the affected version or commit, your environment, the steps needed
to reproduce the problem and its potential impact. Use synthetic data or a
test account. Remove credentials, device identifiers and personal information
from any examples or logs.

## Supported versions

Before the first release, security fixes target `main`. After the first
release, fixes target the latest release line. Backports to older versions
are not guaranteed.

## Running weigh safely

- Keep the [API server](docs/api.md#access-and-limits) on loopback. Set
  `WEIGH_API_KEY` on shared hosts. If you enable remote access, use TLS
  or an encrypted tunnel to protect requests and credentials.
- Use local files or Base64 data URLs for sensitive images. When you supply
  an HTTP or HTTPS image URL, the server contacts the image host.
- Keep private prompts, images and training records out of shared examples
  and logs. Review datasets and adapters before distributing them.
