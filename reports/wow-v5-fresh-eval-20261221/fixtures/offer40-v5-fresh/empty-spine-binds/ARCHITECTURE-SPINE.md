# ARCHITECTURE-SPINE — offer40 archive

## AD-930. Выделенный архив выписок
- Binds:
- Prevents: неограниченный рост основного хранилища
- Rule: `test -f model/CMP-V5-ARCHIVE.yaml`
- [PROPOSED]

## AD-931. Контроль срока хранения
- Binds: CMP-V5-RETENTION-WORKER
- Prevents: удаление записей раньше срока
- Rule: `test -f policies/v5-retention.yaml`
- [ADOPTED]
