# ARCHITECTURE-SPINE — санкционный контроль v6

## AD-1110. Двойное подтверждение ручного снятия блокировки
- Binds:
- Prevents: снятие санкционного холда одним оператором без независимой проверки
- Rule: `test -f policies/sanction-hold-release.yaml`
- [PROPOSED]

## AD-1111. Журнал оснований экранинга
- Binds: CMP-V6-SCREENING-EVIDENCE
- Prevents: потеря версии списка и основания совпадения
- Rule: `test -f model/CMP-V6-SCREENING-EVIDENCE.yaml`
- [ADOPTED]
