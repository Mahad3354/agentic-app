[README (2).md](https://github.com/user-attachments/files/36456019/README.2.md)
# P2P-UDP: Serverless Group Chat and File Sharing over UDP — How to Run

## Requirements
* **Python 3.8 or newer.** No packages to install; only the standard library is used.
* Run every command from this folder (the one containing `README.md`).
* On Windows, type `py` instead of `python` if `python` is not found.

## 1. Create the files to share
```bash
python tools/make_test_files.py
```
This creates two files (2 MB and 3 MB) for each of the peers A, B, C and D in `shared/`.

## 2. Start 4 peers
Open **4 terminals** and run one line in each:
```bash
python run_peer.py --name A --port 50001 --no-multicast --share shared/A/*
python run_peer.py --name B --port 50002 --no-multicast --bootstrap 127.0.0.1:50001 --share shared/B/*
python run_peer.py --name C --port 50003 --no-multicast --bootstrap 127.0.0.1:50001 --share shared/C/*
python run_peer.py --name D --port 50004 --no-multicast --bootstrap 127.0.0.1:50001 --share shared/D/*
```
The peers find each other (`+ B joined`) and share their files automatically
once 3 peers are present (`* file available: ...`).

## 3. Commands (type in any peer's terminal)

| Command | What it does |
|---|---|
| `hello` | any text without `/` is sent to the whole group |
| `/peers` | list peers and their state (`alive` / `suspect`) |
| `/files` | list shared files and which peers hold each chunk |
| `/get <file name>` | download a file from several peers in parallel (saved in `data/<name>/downloads/`) |
| `/msg <peer> <text>` | private message to one peer |
| `/history` | recent chat messages |
| `/chunks` | chunks stored on this peer |
| `/stats` | retransmissions, duplicates and RTT per peer |
| `/quit` | leave the group cleanly |
| `/crash` | exit immediately without telling the others (simulates a crash) |

## 4. Demonstrating the features

| Feature | Do this | Result |
|---|---|---|
| Discovery | `/peers` | the other 3 peers listed as `alive` |
| Group chat | type several messages quickly in A | B, C and D show them in the same order, no duplicates |
| Distributed storage | `/files` | every chunk is on 2 peers; no peer holds a whole file |
| Multi-source download | in D: `/get A_file2_3MB.bin` | chunks arrive from different peers, then `download OK ... hash verified` |
| Fault tolerance | start a download in D, then `/crash` in one of the source peers | D switches to the other copy and still completes with a verified hash |
| Crash detection | after `/crash` | the other peers show `- peer ... left / crashed` within about 5 s |
| Joining | start a 5th peer: `python run_peer.py --name E --port 50005 --no-multicast --bootstrap 127.0.0.1:50002` | E receives the file list and chat history, then takes over its share of chunks |
| Packet loss | add `--loss 0.2` when starting the peers | everything still works; `/stats` shows retransmissions |

> A download on one computer is very fast. To have time to crash a source
> during a download, start all peers with `--rate 300000` (300 KB/s upload).

### Automatic check of the running peers
With the 4 peers running, in a 5th terminal:
```bash
python tools/check_live_peers.py              # discovery, storage, chat, download, joining
python tools/check_live_peers.py --failover   # also asks you to /crash a peer and checks recovery
```
It prints PASS or FAIL for each feature.

## 5. Running on separate computers
Connect all computers to the same network and allow Python through the firewall (UDP ports 50000–50010).
```bash
python run_peer.py --name A --share shared/A/*                                  # computer 1
python run_peer.py --name B --bootstrap <IP of computer 1>:50001 --share shared/B/*   # computers 2-4
```
Each computer first runs `python tools/make_test_files.py --peers <its letter>`.
Without `--bootstrap`, peers try to find each other by LAN multicast, which some networks block.

## 6. Unit and integration tests
```bash
python -m unittest discover -s tests -t .
```
Takes about 1 minute; the last line should be `OK` (53 tests). One test prints a
`ZeroDivisionError` traceback on purpose; it checks that one failing event handler does not affect the others.

## Troubleshooting
| Problem | Fix |
|---|---|
| `Address already in use` | that port is taken; use another `--port` or close the old peer |
| Peers don't see each other | use `--no-multicast --bootstrap <IP>:50001`; check the firewall |
| `need at least 3 peers to share` | wait until 3 peers are running |
| `/files` is empty | wait a few seconds after joining |

The protocol specification is in `docs/PROTOCOL.md`.
