"""Read-only PostgreSQL connections for laptop monitors.

Shared by ``watch_progress.py`` and the ``graffiti monitor`` terminal UI. The
connection is forced read-only server-side and statements are time-bounded, so
a monitor can never modify queues or hold long locks on the production database.
"""
import ipaddress
import json
import os
import socket
import subprocess

import certifi
import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row


def windows_dns_addresses(host):
    """Use Windows DNS when Winsock's getaddrinfo provider is broken.

    Resolve afresh, never pin a cloud database IP. Pass the hostname as data,
    not PowerShell source; neither the DSN nor credentials enter the command.
    """
    command = (
        'Resolve-DnsName -Name $env:GRAFFITI_MONITOR_DNS_HOST -Type A -ErrorAction Stop | '
        'Where-Object IPAddress | Select-Object -ExpandProperty IPAddress | ConvertTo-Json -Compress'
    )
    result = subprocess.run(
        ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command],
        env=dict(os.environ, GRAFFITI_MONITOR_DNS_HOST=host),
        capture_output=True, text=True, timeout=10, check=True,
    )
    values = json.loads(result.stdout)
    if isinstance(values, str):
        values = [values]
    addresses = [str(ipaddress.ip_address(value)) for value in values]
    if not addresses:
        raise ValueError('Windows DNS returned no addresses')
    return ','.join(dict.fromkeys(addresses))


def connect_monitor(dsn, settings, **kwargs):
    try:
        return psycopg.connect(dsn, **kwargs)
    except psycopg.OperationalError:
        host = settings.get('host', os.environ.get('PGHOST', ''))
        hostaddr = settings.get('hostaddr', os.environ.get('PGHOSTADDR', ''))
        # Do not override explicit addresses, multi-host failover, Unix sockets,
        # or failures unrelated to name resolution (auth, TLS, firewall, etc.).
        if os.name != 'nt' or not host or hostaddr or any(c in host for c in ',/:\\'):
            raise
        try:
            socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        except socket.gaierror:
            pass
        else:
            raise
        addresses = windows_dns_addresses(host)
        if ',' in addresses:
            kwargs['host'] = ','.join(host for _ in addresses.split(','))
        # Keep the original host/sslmode: libpq still verifies the certificate
        # against the DNS hostname, not the resolved IP address.
        return psycopg.connect(dsn, hostaddr=addresses, **kwargs)


def connect_readonly(dsn, application_name='graffiti-laptop-monitor'):
    """Open a server-enforced read-only connection with bounded statements."""
    settings = conninfo_to_dict(dsn)
    options = settings.get('options', os.environ.get('PGOPTIONS', ''))
    kwargs = dict(connect_timeout=8, row_factory=dict_row,
        application_name=application_name,
        options=options+' -c default_transaction_read_only=on -c statement_timeout=10000')
    if (settings.get('sslmode', os.environ.get('PGSSLMODE')) in {'verify-ca', 'verify-full'}
            and not settings.get('sslrootcert') and not os.environ.get('PGSSLROOTCERT')):
        kwargs['sslrootcert'] = certifi.where()
    return connect_monitor(dsn, settings, **kwargs)
